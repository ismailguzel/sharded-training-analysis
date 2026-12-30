"""Capture Qwen 9B HSDP-4 training traces and count collectives in a separate step."""

import argparse
from collections import Counter
from contextlib import nullcontext
import json
import math
from pathlib import Path
import time

import torch
import torch.distributed as dist
from transformers import AutoConfig, AutoModelForCausalLM

from qwen9_mesh import GRAD_ACCUM, SEED, build_mesh, collectives, gather, start, wrap


CASES = ("X-D", "L-E", "L-D", "X-E")
LAYOUT_BLOCK = 2
LENGTH = 2048
WARMUP = 5
PROFILED = 2


def summarize_collectives(events):
    counts = Counter(events)
    return [dict(operation=name, buffer_bytes=size, dtype=dtype, calls=count)
            for (name, size, dtype), count in sorted(counts.items())]


def train(config, device, slots, case, length, layout_block):
    mesh = build_mesh(layout_block, case, slots)
    torch.manual_seed(SEED)
    text = config.get_text_config()
    text.use_cache = False
    torch.cuda.reset_peak_memory_stats(device)
    gemma = text.model_type == "gemma4_unified_text"
    model_options = {"attn_implementation": "sdpa"} if gemma else {}
    model = AutoModelForCausalLM.from_config(text, dtype=torch.bfloat16, **model_options).to(device).train()
    if gemma:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    else:
        model.gradient_checkpointing_enable()
    optimizer = wrap(model, mesh, torch.bfloat16)
    setup_peak = torch.cuda.max_memory_allocated(device)
    torch.cuda.reset_peak_memory_stats(device)
    rank = dist.get_rank()
    audit_step = WARMUP + PROFILED
    generator = torch.Generator().manual_seed(SEED + rank)
    tokens = torch.randint(4, text.vocab_size, (audit_step + 1, GRAD_ACCUM, 1, length),
                           generator=generator).to(device)

    records = []
    audit = []
    dist.barrier()
    for step, update in enumerate(tokens):
        if step == WARMUP:
            torch.cuda.profiler.start()
        if step == audit_step:
            torch.cuda.profiler.stop()
        torch.cuda.nvtx.range_push(f"optimizer_step_{step}")
        beginning = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        for micro, batch in enumerate(update):
            sync_replica = case.endswith("-E") or micro == GRAD_ACCUM - 1
            model.set_requires_all_reduce(sync_replica)
            events = []
            capture = collectives(mesh, events) if step == audit_step else nullcontext()
            with capture:
                loss = model(input_ids=batch, labels=batch).loss
                (loss / GRAD_ACCUM).backward()
            if step == audit_step:
                audit.append(summarize_collectives(events))
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        torch.cuda.synchronize(device)
        elapsed = time.perf_counter() - beginning
        torch.cuda.nvtx.range_pop()
        value, gradient_norm = float(loss.detach()), float(norm.to_local())
        if not (math.isfinite(value) and math.isfinite(gradient_norm) and gradient_norm > 0):
            raise ValueError(f"Invalid loss or gradient norm at step {step}")
        records.append(dict(step=step, seconds=elapsed, loss=value, gradient_norm=gradient_norm))
    return gather({
        "rank": rank, "steps": records, "audited_collectives": audit,
        "setup_peak_bytes": setup_peak, "train_peak_bytes": torch.cuda.max_memory_allocated(device),
        "shard_group": dist.get_process_group_ranks(mesh.get_group("shard")),
        "replica_group": dist.get_process_group_ranks(mesh.get_group("replicate")),
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--nodes", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--case", choices=CASES, required=True)
    parser.add_argument("--family", choices=("qwen9", "gemma12"), default="qwen9")
    parser.add_argument("--length", type=int, choices=(2048, 4096), default=LENGTH)
    parser.add_argument("--layout-block", type=int, choices=(1, 2), default=LAYOUT_BLOCK)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    device, rank_map, slots = start(args.nodes.read_text().splitlines())
    try:
        config = AutoConfig.from_pretrained(args.model, local_files_only=True)
        expected = {"qwen9": ("qwen3_5_text", 32), "gemma12": ("gemma4_unified_text", 48)}
        text = config.get_text_config()
        if (text.model_type, text.num_hidden_layers) != expected[args.family]:
            raise ValueError(f"Unexpected text model for {args.family}")
        ranks = train(config, device, slots, args.case, args.length, args.layout_block)
        if dist.get_rank() == 0:
            result = dict(case=args.case, layout_block=args.layout_block, sequence_length=args.length,
                          gradient_accumulation=GRAD_ACCUM, rank_map=rank_map, ranks=ranks,
                          profiled_steps=list(range(WARMUP, WARMUP + PROFILED)),
                          collective_audit_step=WARMUP + PROFILED)
            args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        dist.barrier()
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
