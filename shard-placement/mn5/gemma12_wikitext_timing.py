"""Time one WikiText or synthetic condition on a fixed allocation."""

import argparse
import json
import math
from pathlib import Path
from statistics import mean
from time import perf_counter

import numpy as np
import torch
import torch.distributed as dist
from transformers import AutoConfig, AutoModelForCausalLM

from gemma31_shard import memory
from qwen9_mesh import OPTIMIZER, SEED, build_mesh, gather, start, wrap
from qwen9_wikitext import ACCUMULATION, LENGTH, MODELS, WORLD, load_model, open_tokens


WARMUP = 10
MEASURED = 30
UPDATES = WARMUP + MEASURED
BLOCK_ROWS = UPDATES * ACCUMULATION * WORLD
LOCAL_LAYOUT = {"L": [list(range(start, start + 4)) for start in range(0, WORLD, 4)]}


def load_batches(tokens, block, rank, vocabulary, workload, device):
    start_row = (block - 1) * BLOCK_ROWS + rank
    rows = np.array(tokens[start_row:start_row + BLOCK_ROWS:WORLD], dtype=np.int64)
    if rows.shape != (UPDATES * ACCUMULATION, LENGTH) or rows.min() < 0 or rows.max() >= vocabulary:
        raise ValueError("Unexpected WikiText batch shape or token IDs")
    batches = torch.from_numpy(rows)
    if workload == "synthetic":
        # Draw valid input IDs with replacement from this rank's input window.
        generator = torch.Generator().manual_seed(SEED + start_row)
        flat = batches.flatten()
        batches = flat[torch.randint(flat.numel(), (flat.numel(),), generator=generator)]
    return batches.reshape(UPDATES, ACCUMULATION, 1, LENGTH).to(device)


def time_updates(model, optimizer, batches, strategy, device):
    seconds, losses, norms = [], [], []
    probe = model.get_output_embeddings().weight
    before = probe.to_local().detach().flatten()[:16384].clone()
    dist.barrier()
    for update, batches_for_step in enumerate(batches):
        torch.cuda.synchronize(device)
        started = perf_counter()
        optimizer.zero_grad(set_to_none=True)
        step_losses = []
        for micro, batch in enumerate(batches_for_step):
            if strategy == "L-D":
                model.set_requires_all_reduce(micro == ACCUMULATION - 1)
            loss = model(input_ids=batch, labels=batch, use_cache=False).loss
            (loss / ACCUMULATION).backward()
            step_losses.append(loss.detach())
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        torch.cuda.synchronize(device)
        seconds.append(perf_counter() - started)
        losses.append(torch.stack(step_losses))
        norms.append(norm.to_local().detach())
        if update == 0:
            delta = (probe.to_local().detach().flatten()[:16384] - before).abs().max()
            dist.all_reduce(delta, op=dist.ReduceOp.MAX)
            changed = float(delta)
            if not math.isfinite(changed) or changed <= 0:
                raise ValueError("First AdamW update did not change the checked weights")
    loss_tensors = torch.stack(losses).float()
    norm_values = torch.stack(norms).float().tolist()
    if not torch.isfinite(loss_tensors).all().item() or not all(math.isfinite(n) and n > 0 for n in norm_values):
        raise ValueError("Non-finite loss or invalid gradient norm")
    if int(optimizer.state[probe]["step"].item()) != UPDATES:
        raise ValueError("AdamW step count does not match the measurement window")
    return {"seconds": seconds, "loss_mean": loss_tensors.mean(dim=1).tolist(),
            "gradient_norm": norm_values, "first_weight_update": changed}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--block", type=int, choices=range(1, 5), required=True)
    parser.add_argument("--workload", choices=("synthetic", "real"), required=True)
    parser.add_argument("--strategy", choices=("FSDP2", "L-D", "HSDP8-E"), required=True)
    parser.add_argument("--family", choices=("gemma12", "qwen27"), default="gemma12")
    parser.add_argument("--model-dir", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    gemma = args.family == "gemma12"
    if args.strategy not in ("FSDP2", "L-D" if gemma else "HSDP8-E"):
        raise ValueError("The strategy is outside the frozen pair for this model")
    token_family = "gemma12" if gemma else "qwen9"
    tokens, checkpoint, dataset = open_tokens(args.inputs, args.output, args.family,
                                              required_rows=4 * BLOCK_ROWS, token_family=token_family)
    model_dir = args.model_dir or args.inputs / "models" / checkpoint["repo"]
    device, rank_map, slots = start((args.output / "nodes.txt").read_text().splitlines())
    try:
        rank = dist.get_rank()
        torch.manual_seed(SEED)
        mesh = build_mesh(args.block, args.strategy, slots, hsdp4=LOCAL_LAYOUT)
        torch.cuda.reset_peak_memory_stats(device)
        setup_start = perf_counter()
        loaded_bytes = 0
        if args.workload == "real":
            model, _, _, loaded_bytes = load_model(model_dir, device, args.family, mesh=mesh)
            optimizer = torch.optim.AdamW(model.parameters(), **OPTIMIZER)
        else:
            config = AutoConfig.from_pretrained(model_dir, local_files_only=True).get_text_config()
            if (config.model_type, config.num_hidden_layers) != MODELS[args.family][2:]:
                raise ValueError(f"Unexpected {args.family} text configuration")
            config.use_cache = False
            options = {"attn_implementation": "sdpa"} if gemma else {}
            model = AutoModelForCausalLM.from_config(config, dtype=torch.bfloat16, **options).to(device).train()
            if gemma:
                model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            else:
                model.gradient_checkpointing_enable()
            optimizer = wrap(model, mesh, torch.bfloat16)
        setup_memory = memory(device)
        setup_seconds = perf_counter() - setup_start
        expected_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
        torch.cuda.reset_peak_memory_stats(device)
        batches = load_batches(tokens, args.block, rank, model.config.vocab_size, args.workload, device)
        record = time_updates(model, optimizer, batches, args.strategy, device)
        ranks = gather({"rank": rank, "setup_seconds": setup_seconds, "setup_memory": setup_memory,
                        "train_memory": memory(device), "checkpoint_shard_bytes": loaded_bytes, **record})
        if rank == 0:
            replicas = mesh.size(0) if mesh.ndim == 2 else 1
            if args.workload == "real" and sum(r["checkpoint_shard_bytes"] for r in ranks) != replicas * expected_bytes:
                raise ValueError("Checkpoint shard bytes do not cover every replica")
            step_max = [max(r["seconds"][i] for r in ranks) for i in range(WARMUP, UPDATES)]
            summary = {
                "status": "PASS", "block": args.block, "workload": args.workload, "strategy": args.strategy,
                "model": checkpoint["repo"], "model_revision": checkpoint["revision"],
                "dataset_revision": dataset["revision"], "packed_sha256": dataset["models"][token_family]["sha256"],
                "sequence_length": LENGTH, "gradient_accumulation": ACCUMULATION,
                "warmup": WARMUP, "measured": MEASURED,
                "source_rows": [(args.block - 1) * BLOCK_ROWS, args.block * BLOCK_ROWS],
                "rank_slots": rank_map, "mesh_ranks": mesh.mesh.tolist(),
                "mean_seconds": mean(step_max), "max_rank_seconds": step_max, "ranks": ranks,
            }
            file = args.output / f"{args.workload}-{args.strategy}.json"
            file.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
        dist.barrier()
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
