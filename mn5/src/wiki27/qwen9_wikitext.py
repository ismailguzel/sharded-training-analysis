"""Verify distributed text training with pinned Qwen or Gemma and WikiText data."""

import argparse
import json
import math
from pathlib import Path
from statistics import mean
import time

import numpy as np
from safetensors import safe_open
import torch
import torch.distributed as dist
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard
from torch.distributed.tensor import DTensor
from transformers import AutoConfig, AutoModelForCausalLM
import transformers

from gemma31_shard import gpu_setup, load_shards, memory, restore_derived_buffers


WORLD = 16
LENGTH = 4096
ACCUMULATION = 8
UPDATES = 3
MODELS = {
    "qwen9": ("Qwen/Qwen3.5-9B", "qwen3_5", "qwen3_5_text", 32),
    "qwen27": ("Qwen/Qwen3.6-27B", "qwen3_5", "qwen3_5_text", 64),
    "gemma12": ("google/gemma-4-12B", "gemma4_unified", "gemma4_unified_text", 48),
    "gemma31": ("google/gemma-4-31B", "gemma4", "gemma4_text", 60),
}
CHECKPOINT_PREFIX = "model.language_model."


def checkpoint_mapping(model, directory):
    index_path = directory / "model.safetensors.index.json"
    if index_path.is_file():
        index = json.loads(index_path.read_text())["weight_map"]
    else:
        filename = "model.safetensors"
        with safe_open(directory / filename, framework="pt", device="cpu") as checkpoint:
            index = {name: filename for name in checkpoint.keys()}
    mapped = {
        "model." + name.removeprefix(CHECKPOINT_PREFIX): (name, shard)
        for name, shard in index.items() if name.startswith(CHECKPOINT_PREFIX)
    }
    mapped.update({name: (name, shard) for name, shard in index.items() if name.startswith("lm_head.")})
    parameters = list(dict(model.named_parameters()))
    persistent, nonpersistent = set(), set()
    for name, _ in model.named_buffers():
        owner, _, attribute = name.rpartition(".")
        buffer_names = model.get_submodule(owner)._non_persistent_buffers_set
        (nonpersistent if attribute in buffer_names else persistent).add(name)
    expected = set(parameters) | persistent
    if expected != mapped.keys():
        raise ValueError(f"Checkpoint mismatch: missing {expected - mapped.keys()}, extra {mapped.keys() - expected}")
    return mapped, parameters, sorted(persistent), nonpersistent


def load_model(directory, device, family, *, mesh=None):
    base = AutoConfig.from_pretrained(directory, local_files_only=True)
    config = base.get_text_config()
    repo, model_type, text_type, layers = MODELS[family]
    if (base.model_type, config.model_type, config.num_hidden_layers) != (model_type, text_type, layers):
        raise ValueError(f"Expected the {repo} text configuration")
    config.use_cache = False
    gemma = family in ("gemma12", "gemma31")
    model_options = {"attn_implementation": "sdpa"} if gemma else {}
    with torch.device("meta"):
        model = AutoModelForCausalLM.from_config(config, dtype=torch.bfloat16, **model_options)
    mapped, parameters, buffers, nonpersistent = checkpoint_mapping(model, directory)
    if any(not p.is_meta for p in model.parameters()):
        raise ValueError("Allocated an unsharded model parameter")
    parameter_count = sum(p.numel() for p in model.parameters())
    if gemma:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    else:
        model.gradient_checkpointing_enable()
    if mesh is None:
        mesh = DeviceMesh.from_group(dist.group.WORLD, "cuda", mesh_dim_names=("shard",))
    policy = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.bfloat16)
    for layer in model.model.layers:
        fully_shard(layer, mesh=mesh, mp_policy=policy, reshard_after_forward=True)
    fully_shard(model, mesh=mesh, mp_policy=policy, reshard_after_forward=True)
    model.to_empty(device=device)
    if (model.get_input_embeddings().weight is model.get_output_embeddings().weight) != config.tie_word_embeddings:
        raise ValueError("Materialization changed the checkpoint embedding layout")
    local_bytes = load_shards(model, directory, mapped, parameters, buffers, mesh)
    if gemma:
        restore_derived_buffers(model, config, nonpersistent, device)
    else:
        rotary = type(model.model.rotary_emb)(config, device=device)
        derived = {f"model.rotary_emb.{name}": value for name, value in rotary.named_buffers()}
        if nonpersistent != derived.keys():
            raise ValueError(f"Unhandled derived buffers: {nonpersistent ^ derived.keys()}")
        with torch.no_grad():
            for name, value in derived.items():
                model.get_buffer(name).copy_(value)
    return model.train(), parameter_count, len(mapped), local_bytes


def open_tokens(inputs, output, family, *, required_rows=UPDATES * WORLD * ACCUMULATION, token_family=None):
    checkpoint = json.loads((output / "model.json").read_text())
    manifest = json.loads((output / "wikitext.json").read_text())
    repo = MODELS[family][0]
    token_family = token_family or family
    spec = manifest["models"][token_family]
    if (checkpoint["repo"] != repo or spec["repo"] != MODELS[token_family][0]
            or (token_family == family and spec["revision"] != checkpoint["revision"])
            or manifest["dataset"] != "Salesforce/wikitext" or manifest["split"] != "train"
            or manifest["config"] != "wikitext-103-raw-v1" or spec["dtype"] != "<u4"
            or spec["file"] != f"{token_family}.train.u32"):
        raise ValueError("Token manifest does not match the pinned model checkpoint and WikiText split")
    rows, width = spec["shape"]
    file = inputs / "packed/wikitext-103-raw-v1-4096" / spec["file"]
    if width != LENGTH or rows < required_rows or file.stat().st_size != rows * width * 4:
        raise ValueError("Packed token file has the wrong shape or size")
    return np.memmap(file, dtype="<u4", mode="r", shape=(rows, width)), checkpoint, manifest


def train(model, tokens, device, rank):
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, betas=(0.9, 0.95),
                                 weight_decay=0.1, foreach=False)
    probe = model.get_output_embeddings().weight
    results, indices = [], []
    for step in range(UPDATES):
        start = time.monotonic()
        optimizer.zero_grad(set_to_none=True)
        losses = []
        for micro in range(ACCUMULATION):
            index = (step * ACCUMULATION + micro) * WORLD + rank
            row = np.array(tokens[index], dtype=np.int64)
            if row.min() < 0 or row.max() >= model.config.vocab_size:
                raise ValueError(f"Out-of-vocabulary token in block {index}")
            batch = torch.from_numpy(row).unsqueeze(0).to(device)
            loss = model(input_ids=batch, labels=batch, use_cache=False).loss
            (loss / ACCUMULATION).backward()
            losses.append(loss.detach())
            indices.append(index)
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        norm = float(norm.to_local() if isinstance(norm, DTensor) else norm)
        loss_values = torch.stack(losses).float().cpu().tolist()
        if not all(math.isfinite(v) for v in loss_values) or not math.isfinite(norm) or norm <= 0:
            raise ValueError(f"Invalid training loss or gradient norm in update {step + 1}")
        local = probe.to_local().detach().flatten()[:16384]
        before = local.clone()
        optimizer.step()
        optimizer_step = int(optimizer.state[probe]["step"].item())
        if optimizer_step != step + 1:
            raise ValueError(f"Unexpected AdamW step counter: {optimizer_step}")
        change = (probe.to_local().detach().flatten()[:16384] - before).abs().max()
        dist.all_reduce(change, op=dist.ReduceOp.MAX)
        max_change = change.item()
        if not math.isfinite(max_change) or max_change <= 0:
            raise ValueError("AdamW did not update the checked output weights")
        event = {"step": step + 1, "loss_mean": mean(loss_values), "gradient_norm": norm,
                 "max_weight_update": max_change, "wall_seconds": time.monotonic() - start}
        results.append(event)
        print(json.dumps(event), flush=True)
    return {"optimizer_steps": results, "token_blocks": indices}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--family", choices=MODELS, default="qwen9")
    args = parser.parse_args()
    torch.set_num_threads(2)
    tokens, checkpoint, dataset = open_tokens(args.inputs, args.output, args.family)
    rank, device, gpu = gpu_setup(WORLD)
    try:
        torch.manual_seed(1234)
        model, parameters, tensors, local_bytes = load_model(args.inputs / "models" / checkpoint["repo"], device, args.family)
        load_memory = memory(device)
        torch.cuda.reset_peak_memory_stats(device)
        print(json.dumps({"event": "checkpoint_loaded", "rank": rank, "local_bytes": local_bytes}), flush=True)
        report = train(model, tokens, device, rank)
        ranks = [None] * WORLD
        dist.all_gather_object(ranks, {**gpu, **report, "checkpoint_shard_bytes": local_bytes,
                                      "load_memory": load_memory, "train_memory": memory(device)})
        if rank == 0:
            blocks = sorted(block for item in ranks for block in item["token_blocks"])
            if blocks != list(range(UPDATES * WORLD * ACCUMULATION)):
                raise ValueError("Ranks did not process the planned non-overlapping token blocks")
            expected_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
            if sum(item["checkpoint_shard_bytes"] for item in ranks) != expected_bytes:
                raise ValueError("Loaded checkpoint shards do not add up to the text model")
            summary = {"status": "PASS", "model": checkpoint["repo"], "revision": checkpoint["revision"],
                       "dataset": dataset["dataset"], "dataset_revision": dataset["revision"],
                       "packed_sha256": dataset["models"][args.family]["sha256"], "torch": torch.__version__,
                       "transformers": transformers.__version__, "text_parameters": parameters,
                       "checkpoint_tensors": tensors, "strategy": "FSDP2", "sequence_length": LENGTH,
                       "gradient_accumulation": ACCUMULATION, "input_tokens": len(blocks) * LENGTH,
                       "optimizer_steps": UPDATES, "ranks": ranks}
            (args.output / "wikitext-train.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
        dist.barrier()
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
