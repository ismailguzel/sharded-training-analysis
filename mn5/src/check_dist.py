"""Test NCCL reduction correctness and bandwidth with one process per GPU.

Use NCCL_DEBUG=INFO to inspect the transport selected for inter-node traffic.
"""
import os
import time

import torch
import torch.distributed as dist

from dist_utils import init_from_slurm


def main():
    rank, world, local_rank, dev = init_from_slurm()
    host = os.environ.get("SLURMD_NODENAME", "?")
    print(f"[rank {rank}/{world}] host={host} local_rank={local_rank} cuda_dev={dev}", flush=True)

    t = torch.ones(1, device="cuda") * (rank + 1)
    dist.all_reduce(t)
    expected = world * (world + 1) / 2
    assert t.item() == expected, f"Incorrect all_reduce result: {t.item()} != {expected}"

    # Exclude the warmup from the bandwidth measurement.
    big = torch.ones(256 * 1024 * 1024, device="cuda")
    for i in range(5):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        dist.all_reduce(big)
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        if rank == 0 and i > 0:
            algbw = big.numel() * 4 / dt / 1e9
            busbw = algbw * 2 * (world - 1) / world
            print(f"all_reduce 1GB: {dt*1000:.1f} ms  algbw={algbw:.1f} GB/s  busbw={busbw:.1f} GB/s", flush=True)

    dist.barrier()
    if rank == 0:
        print("srun, torch.distributed and NCCL checks passed.", flush=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
