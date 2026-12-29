import json
import os
import socket
import sys
from datetime import timedelta

import torch
import torch.distributed as dist


def check_collective(name, collective, output, expected, mib, rank):
    collective()
    if not torch.equal(output, expected):
        raise RuntimeError(f"{name} returned incorrect data on rank {rank}")

    for _ in range(5):
        collective()
    dist.barrier(device_ids=[0])
    torch.cuda.synchronize()

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    iterations = 20
    start.record()
    for _ in range(iterations):
        collective()
    end.record()
    end.synchronize()
    print(json.dumps({
        "rank": rank,
        "collective": name,
        "shard_mib": mib,
        "iterations": iterations,
        "mean_ms": start.elapsed_time(end) / iterations,
        "correct": True,
    }))


def main():
    rank = int(os.environ["SLURM_PROCID"])
    world_size = int(os.environ.get("SLURM_STEP_NUM_TASKS", os.environ["SLURM_NTASKS"]))
    if world_size != 2 or torch.cuda.device_count() != 1:
        raise RuntimeError("The probe requires two ranks with one visible GPU each")

    torch.cuda.set_device(0)
    device = torch.device("cuda", 0)
    print(json.dumps({
        "mode": sys.argv[1],
        "rank": rank,
        "node": socket.gethostname().split(".")[0],
        "gpu": torch.cuda.get_device_name(0),
        "gpu_uuid": str(getattr(torch.cuda.get_device_properties(0), "uuid", "")),
        "visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "step_gpus": os.environ.get("SLURM_STEP_GPUS"),
        "nccl": torch.cuda.nccl.version(),
        "gdr_level": os.environ.get("NCCL_NET_GDR_LEVEL"),
    }))
    dist.init_process_group(
        backend="nccl", rank=rank, world_size=world_size,
        device_id=device, timeout=timedelta(seconds=90),
    )
    try:
        for mib in (4, 32, 128):
            elements = mib * 1024**2 // 4
            shard = torch.full((elements,), float(rank + 1), device=device, dtype=torch.float32)
            gathered = torch.empty((2 * elements,), device=device, dtype=torch.float32)
            expected = torch.empty_like(gathered)
            expected[:elements].fill_(1.0)
            expected[elements:].fill_(2.0)
            check_collective(
                "all_gather", lambda: dist.all_gather_into_tensor(gathered, shard),
                gathered, expected, mib, rank,
            )
            scatter_input = torch.full_like(gathered, float(rank + 1))
            reduced = torch.empty_like(shard)
            check_collective(
                "reduce_scatter", lambda: dist.reduce_scatter_tensor(reduced, scatter_input),
                reduced, torch.full_like(reduced, 3.0), mib, rank,
            )
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
