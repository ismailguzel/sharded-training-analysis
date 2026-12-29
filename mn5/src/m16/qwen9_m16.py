"""Run one Qwen 9B M16 condition using the validated pilot training path."""

import argparse
import json
from pathlib import Path

import torch
import torch.distributed as dist
from transformers import AutoConfig

from qwen9_mesh import start, time_case


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--nodes", type=Path, required=True)
    parser.add_argument("--design", type=Path, required=True)
    parser.add_argument("--case", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    design = json.loads(args.design.read_text())
    if args.case not in design["order"]:
        raise ValueError(f"Case {args.case} is absent from the frozen block order")
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    device, ranks, slots = start(args.nodes.read_text().splitlines())
    try:
        config = AutoConfig.from_pretrained(args.model, local_files_only=True)
        if config.model_type != "qwen3_5" or config.get_text_config().num_hidden_layers != 32:
            raise ValueError("Expected Qwen3.5-9B")
        result = time_case(config, device, slots, design["block"], args.case,
                           hsdp4=design["hsdp4"], length=design["sequence_length"],
                           warmup=design["warmup"], measured=design["measured"])
        if dist.get_rank() == 0:
            args.output.write_text(json.dumps({"status": "PASS", "rank_map": ranks, "results": result},
                                              indent=2, allow_nan=False) + "\n")
        dist.barrier()
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
