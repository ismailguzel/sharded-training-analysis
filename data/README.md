# Measurement records

[MN5](mn5/) and [TRUBA](truba/) each contain conditions.csv and rank0_steps.csv. Allocation labels are de-identified. Match records by allocation and condition. Each allocation is one experimental unit. The series field selects the workload.

| Column | Meaning |
| --- | --- |
| gpus, tokens | GPU count and tokens per sequence |
| condition, order | Strategy and one-based launch position within the block |
| included | 1 for eligible records, 0 for excluded cases retained for audit |
| seconds | Mean seconds per optimizer update for one condition in one allocation |
| peak_gib | Maximum PyTorch allocation in GiB within the stated measurement window |
| step | Zero-based optimizer update in rank-zero records |

For 9B and 12B, average the rank maximum at each of 30 measured updates after ten warmups. Training memory includes warmup and excludes setup. For 27B in the cross-system comparison, average rank-zero steps 10–39 and 50–79. MN5 resets the peak counter after setup. TRUBA includes setup. Compare memory within a system.

Aggregate times use geometric means on MN5 and arithmetic means on TRUBA. Global input tokens/s equals eight microsteps times GPUs times sequence length divided by aggregate seconds. Divide by GPU count for the per-GPU rate. Weak-scaling efficiency is 100 times reference time divided by target time at constant work per GPU. Different GPU counts use separate allocations.

[Protocol](protocol.json) records planned meshes, data windows and exclusions. [Versions](versions.json) records software preflights and source metadata. [Checksums](SHA256SUMS) cover the split data. The paper's [S1 archive](../shard-placement/shard-evidence.zip) combines the rows from both platforms. [S2](../shard-placement/mn5-audit.zip) contains the MN5 timing arrays and diagnostic records.

[S3](../shard-placement/nsight-mn5.zip) reproduces the [exposed NCCL time contrasts](mn5/nsight-exposure.csv) in seconds per captured step. Each profile contributes one allocation-level contrast.

[S4](../shard-placement/qwen27-paired.zip) covers eight separate Qwen 27B blocks. Use the same 30 rank maxima as for the 9B and 12B workloads. The two placement layouts span two and four nodes per shard.
