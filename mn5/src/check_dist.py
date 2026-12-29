"""Adım 0 sağlık testi: model/framework OLMADAN srun + torch + NCCL doğrulaması.

Kullanım (2 düğüm):
    sbatch --nodes=2 --export=ALL,STRATEGY=check,REP=0,PROFILE=0 slurm/run_cell.sbatch
veya elle:
    srun --nodes=2 --ntasks-per-node=4 python src/check_dist.py

Doğrular:
  1. Tüm rank'ler görülüyor mu (world size doğru mu)
  2. NCCL all_reduce sonucu doğru mu
  3. Büyük tensörde (1 GB) düğümler arası bant genişliği makul mü
NCCL_DEBUG=INFO logunda 'NET/IB' seçildiğini AYRICA kontrol et — 'NET/Socket' görünüyorsa
InfiniBand kullanılmıyor demektir (NCCL_IB_HCA / NCCL_SOCKET_IFNAME ayarla).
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

    # 1-2: doğruluk
    t = torch.ones(1, device="cuda") * (rank + 1)
    dist.all_reduce(t)
    expected = world * (world + 1) / 2
    assert t.item() == expected, f"all_reduce yanlis: {t.item()} != {expected}"

    # 3: 1 GB all_reduce bant genişliği (5 tekrar, ilki ısınma)
    big = torch.ones(256 * 1024 * 1024, device="cuda")  # 1 GB fp32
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
        print("CHECK OK: srun + torch.distributed + NCCL calisiyor.", flush=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
