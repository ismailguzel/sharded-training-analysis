#!/usr/bin/env python3
"""Load Gemma 31B text weights into FSDP2 shards and check GPU memory."""

import argparse
from contextlib import ExitStack
from datetime import timedelta
import json
import math
import os
from pathlib import Path
import time

from safetensors import safe_open
import torch
import torch.distributed as dist
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard
from torch.distributed.tensor import DTensor, Replicate, Shard
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
import transformers


WORLD = 4
CHECKPOINT_PREFIX = "model.language_model."
TEXT = "This short text is used to verify a language model after loading its weights."


def gpu_setup(world=WORLD):
    rank = int(os.environ["SLURM_PROCID"])
    local = int(os.environ["SLURM_LOCALID"])
    count = torch.cuda.device_count()
    if int(os.environ["SLURM_NTASKS"]) != world or count not in (1, 4) or not 0 <= local < 4:
        raise ValueError(f"Unexpected number of ranks or visible GPUs: {world=} {rank=} {local=} {count=}")
    device = torch.device("cuda", 0 if count == 1 else local)
    torch.cuda.set_device(device)
    torch.empty(1, device=device)
    dist.init_process_group("nccl", rank=rank, world_size=world, device_id=device, timeout=timedelta(minutes=5))
    props = torch.cuda.get_device_properties(device)
    gpu = {
        "rank": rank, "node": os.environ["SLURMD_NODENAME"], "uuid": str(props.uuid),
        "total_bytes": props.total_memory, "name": props.name, "slot": local,
    }
    gpus = [None] * world
    dist.all_gather_object(gpus, gpu)
    nodes = {x["node"] for x in gpus}
    if (len(nodes) != world // 4 or len({x["uuid"] for x in gpus}) != world
            or any({x["slot"] for x in gpus if x["node"] == node} != {0, 1, 2, 3} for node in nodes)):
        raise ValueError(f"Expected four distinct GPUs per node: {gpus}")
    return rank, device, gpu


def memory(device):
    torch.cuda.synchronize(device)
    return {
        "allocated_bytes": torch.cuda.memory_allocated(device),
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
        "peak_reserved_bytes": torch.cuda.max_memory_reserved(device),
    }


def checkpoint_names(model, index):
    text_weights = {
        "model." + name.removeprefix(CHECKPOINT_PREFIX): (name, shard)
        for name, shard in index.items() if name.startswith(CHECKPOINT_PREFIX)
    }
    parameters = dict(model.named_parameters())
    persistent, nonpersistent = set(), set()
    for name, _ in model.named_buffers():
        owner_name, _, attribute = name.rpartition(".")
        owner = model.get_submodule(owner_name)
        target = nonpersistent if attribute in owner._non_persistent_buffers_set else persistent
        target.add(name)
    expected = parameters.keys() | persistent
    if expected != text_weights.keys():
        raise ValueError(f"Checkpoint/text mismatch: missing {expected - text_weights.keys()}, "
                         f"unexpected {text_weights.keys() - expected}")
    return text_weights, list(parameters), sorted(persistent), nonpersistent


@torch.no_grad()
def load_shards(model, directory, mapped, names, buffer_names, mesh):
    """Read only the local rows of each parameter from the pinned safetensors."""
    shard_mesh = mesh["shard"] if mesh.ndim == 2 else mesh
    placements = (Replicate(), Shard(0)) if mesh.ndim == 2 else (Shard(0),)
    rank = shard_mesh.get_local_rank()
    world = shard_mesh.size()
    total_local_bytes = 0
    with ExitStack() as stack:
        readers = {
            shard: stack.enter_context(safe_open(directory / shard, framework="pt", device="cpu"))
            for shard in {shard for _, shard in mapped.values()}
        }
        for name in names:
            parameter = model.get_parameter(name)
            if not isinstance(parameter, DTensor) or parameter.placements != placements:
                raise ValueError(f"Unexpected FSDP2 destination for {name}")
            local = parameter.to_local()
            key, shard = mapped[name]
            source = readers[shard].get_slice(key)
            shape = tuple(source.get_shape())
            if shape != tuple(parameter.shape):
                raise ValueError(f"Unexpected checkpoint shape for {name}: {shape} vs {tuple(parameter.shape)}")
            chunk_size = (shape[0] + world - 1) // world
            start = min(rank * chunk_size, shape[0])
            end = min(start + chunk_size, shape[0])
            if local.shape != (end - start, *shape[1:]):
                raise ValueError(f"Unexpected local shard shape for {name}: {local.shape}")
            if end > start:
                local.copy_(source[start:end])
            total_local_bytes += local.numel() * local.element_size()
        for name in buffer_names:
            key, shard = mapped[name]
            model.get_buffer(name).copy_(readers[shard].get_tensor(key))
    return total_local_bytes


@torch.no_grad()
def restore_derived_buffers(model, config, nonpersistent, device):
    rot = model.model.rotary_emb
    reference = type(rot)(config, device=device)
    expected = {"model.embed_tokens.embed_scale"}
    for name, value in reference.named_buffers():
        full_name = "model.rotary_emb." + name
        model.get_buffer(full_name).copy_(value)
        expected.add(full_name)
    if nonpersistent != expected:
        raise ValueError(f"Unhandled derived buffers: {nonpersistent ^ expected}")
    model.model.embed_tokens.embed_scale.fill_(config.hidden_size ** 0.5)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    rank, device, gpu = gpu_setup()
    try:
        directory = args.inputs / "models/google/gemma-4-31B"
        manifest = json.loads((args.inputs / "manifests/gemma-4-31B.json").read_text())
        if manifest["repo"] != "google/gemma-4-31B":
            raise ValueError("Incorrect checkpoint manifest")
        index = json.loads((directory / "model.safetensors.index.json").read_text())["weight_map"]
        base = AutoConfig.from_pretrained(directory, local_files_only=True)
        text = base.get_text_config()
        if base.model_type != "gemma4" or text.model_type != "gemma4_text" or text.num_hidden_layers != 60:
            raise ValueError("Expected the Gemma 4 31B dense checkpoint")
        text.use_cache = False
        torch.cuda.reset_peak_memory_stats(device)
        start = time.monotonic()
        with torch.device("meta"):
            model = AutoModelForCausalLM.from_config(text, dtype=torch.bfloat16, attn_implementation="sdpa")
        mapped, parameters, buffers, nonpersistent = checkpoint_names(model, index)
        if model.lm_head.weight is not model.model.embed_tokens.weight:
            raise ValueError("Expected tied input and output embeddings in the meta model")
        if any(not p.is_meta for p in model.parameters()):
            raise ValueError("Model allocated a parameter before FSDP2 wrapping")
        global_parameters = sum(p.numel() for p in model.parameters())
        mesh = DeviceMesh.from_group(dist.group.WORLD, "cuda", mesh_dim_names=("shard",))
        policy = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.bfloat16)
        for layer in model.model.layers:
            fully_shard(layer, mesh=mesh, mp_policy=policy, reshard_after_forward=True)
        fully_shard(model, mesh=mesh, mp_policy=policy, reshard_after_forward=True)
        model.to_empty(device=device)
        if model.lm_head.weight is not model.model.embed_tokens.weight:
            raise ValueError("FSDP2 materialization broke the tied embedding")
        local_bytes = load_shards(model, directory, mapped, parameters, buffers, mesh)
        restore_derived_buffers(model, text, nonpersistent, device)
        load = memory(device)
        load["seconds"] = time.monotonic() - start
        print(json.dumps({"rank": rank, "shard_bytes": local_bytes, "load": load}), flush=True)

        tokenizer = AutoTokenizer.from_pretrained(directory, local_files_only=True)
        tokenized = tokenizer(TEXT, return_tensors="pt")
        tokens = tokenized["input_ids"].to(device)
        mask = tokenized["attention_mask"].to(device)
        torch.cuda.reset_peak_memory_stats(device)
        model.train()
        loss = model(input_ids=tokens, attention_mask=mask, labels=tokens).loss
        forward = memory(device)
        loss_value = float(loss.detach())
        if not math.isfinite(loss_value):
            raise ValueError("Non-finite loss after sharded checkpoint load")
        torch.cuda.reset_peak_memory_stats(device)
        loss.backward()
        backward = memory(device)
        gradients = [p.grad.to_local() for p in model.parameters() if p.grad is not None]
        gradient_bytes = sum(g.numel() * g.element_size() for g in gradients)
        if not gradient_bytes or not torch.stack([torch.isfinite(g).all() for g in gradients]).all().item():
            raise ValueError("Missing or non-finite gradient shards")
        reports = [None] * WORLD
        dist.all_gather_object(reports, {
            **gpu, "local_parameter_bytes": local_bytes, "local_gradient_bytes": gradient_bytes,
            "load": load, "forward": forward, "backward": backward, "loss": loss_value,
        })
        expected_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
        if sum(x["local_parameter_bytes"] for x in reports) != expected_bytes:
            raise ValueError("Local shards do not add up to the full parameter size")
        if max(x["loss"] for x in reports) - min(x["loss"] for x in reports) > 1e-4:
            raise ValueError("Loss differs between ranks on identical token IDs")
        if rank == 0:
            args.output.write_text(json.dumps({
                "status": "PASS", "repo": manifest["repo"], "revision": manifest["revision"],
                "torch": torch.__version__, "transformers": transformers.__version__,
                "text_parameters": global_parameters, "checkpoint_tensors_loaded": len(mapped),
                "shard_count": WORLD, "tokens_per_rank": tokens.numel(), "optimizer_state_created": False,
                "ranks": reports,
            }, indent=2) + "\n")
        dist.barrier()
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
