#!/usr/bin/env python3
"""Run a short full-model Gemma 12B text compatibility check on MN5."""

import argparse
import json
import math
from pathlib import Path
import sys

import torch
import torch.distributed as dist
from transformers import AutoConfig, AutoModelForCausalLM


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--helpers", type=Path, required=True)
    parser.add_argument("--nodes", type=Path, required=True)
    parser.add_argument("--case", choices=("FSDP2", "L-E"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(args.helpers))
    from qwen9_mesh import build_mesh, gather, start, wrap

    torch.set_num_threads(2)
    device, ranks, slots = start(args.nodes.read_text().splitlines())
    mesh = build_mesh(1, args.case, slots)
    config = AutoConfig.from_pretrained(args.model, local_files_only=True).get_text_config()
    if config.model_type != "gemma4_unified_text" or config.num_hidden_layers != 48:
        raise ValueError("Expected the Gemma 4 12B Unified text model")
    config.use_cache = False
    torch.manual_seed(1234)
    torch.cuda.reset_peak_memory_stats(device)
    model = AutoModelForCausalLM.from_config(config, dtype=torch.bfloat16, attn_implementation="sdpa")
    model = model.to(device).train()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    optimizer = wrap(model, mesh, torch.bfloat16)
    torch.cuda.synchronize(device)
    setup_peak = torch.cuda.max_memory_allocated(device)
    torch.cuda.reset_peak_memory_stats(device)
    generator = torch.Generator().manual_seed(1234 + dist.get_rank())
    batches = torch.randint(4, config.vocab_size, (3, 8, 1, 2048), generator=generator).to(device)
    updates = []
    for number, update in enumerate(batches, 1):
        optimizer.zero_grad(set_to_none=True)
        losses = []
        for tokens in update:
            loss = model(input_ids=tokens, labels=tokens).loss
            (loss / len(update)).backward()
            losses.append(loss.detach())
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        loss_mean = float(torch.stack(losses).mean())
        grad_norm = float(norm.to_local())
        if not math.isfinite(loss_mean) or not math.isfinite(grad_norm) or grad_norm <= 0:
            raise ValueError(f"Nonfinite or zero update in step {number}")
        updates.append({"step": number, "loss": loss_mean, "gradient_norm": grad_norm})
    torch.cuda.synchronize(device)
    report = gather({
        "rank": dist.get_rank(), "updates": updates, "setup_peak_bytes": setup_peak,
        "training_peak_bytes": torch.cuda.max_memory_allocated(device),
        "training_peak_reserved_bytes": torch.cuda.max_memory_reserved(device),
    })
    if dist.get_rank() == 0:
        args.output.write_text(json.dumps({
            "status": "PASS", "model_class": type(model).__name__, "case": args.case,
            "world": dist.get_world_size(), "sequence_length": 2048, "gradient_accumulation": 8,
            "initialization": "random", "rank_map": ranks, "ranks": report,
        }, indent=2) + "\n")
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
