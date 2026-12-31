# MareNostrum 5 measurements

[Condition records](conditions.csv) use one label per allocation. The [rank-zero steps](rank0_steps.csv) cover B16 only. [Diagnostics](diagnostics.json) are distinct from timing repetitions.

| Series | Workload | Allocations and scope |
| --- | --- | --- |
| m16 | Qwen 9B, 16 GPUs | Four complete blocks each at 2,048 and 4,096 tokens |
| v16 | Gemma 12B, 16 GPUs | Four complete blocks at each length. The five cases in v16-16-4096-3x have included=0. The complete block v16-16-4096-3 uses a separate allocation |
| m8, g8 | Qwen 9B and Gemma 12B, 8 GPUs | Four blocks per model at 4,096, FSDP2 and local HSDP-4 E/D |
| wiki | Gemma 12B, 16 GPUs | Four paired blocks at 4,096. Real text and released weights change together relative to synthetic tokens and random weights |
| b16, b32 | Qwen 27B | Four complete blocks at each scale. The [S2 audit](../../shard-placement/mn5-audit.zip) covers all 80 rank-zero steps at both scales |

L and X denote local and cross-node four-GPU shard groups. E synchronizes replicas on every microstep and D on the eighth. Both schedules reduce within shards on every microstep. FSDP2 denotes full sharding. HSDP8 uses contiguous groups of eight. For 27B, F is full sharding, H is HSDP-8 E, A and K are ZeRO-3 with overlap enabled and disabled.

The [designs](../../mn5/configs/) preserve the planned orders. Each wiki window has 5,120 packed sequences. No separate effect of text or initial weights is identified. The placement estimates include complete blocks only.

## Nsight Systems

The [exposure table](nsight-exposure.csv) lists five complete profiling allocations. Each condition covers two optimizer steps on 16 GPUs. The [offline analysis](../../reproduction/replay_nsight.py) reads [S3](../../shard-placement/nsight-mn5.zip), including 256 rank summaries at 4,096 tokens and the Qwen 2,048-token aggregate from S1.

Each schedule has a placement penalty X minus L. The last three columns give the change in that penalty under deferral for NCCL kernel time, overlap with other kernels and exposed NCCL time. In all four 4,096-token captures, deferral increased the cross-node penalty in total NCCL time. The increase in overlap more than offset it, reducing the penalty in exposed time. Profile allocations are separate from the unprofiled timing blocks.

[S4](../../shard-placement/qwen27-paired.zip) stores the Qwen 27B placement and workload trials separately from the B16 and B32 rank-zero measurements.
