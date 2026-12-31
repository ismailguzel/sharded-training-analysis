# Reproduce the paper

Run these commands from the repository root with Python 3.10+ and assertions enabled.

```sh
python3 -I reproduction/verify.py
python3 -I reproduction/replay.py > report.txt
python3 -I reproduction/replay_nsight.py > profiles.txt
python3 -I reproduction/replay_qwen27.py > paired.txt
python3 -I reproduction/sensitivity.py > sensitivity.txt
python3 -I truba/analysis/analyze.py > truba.txt
```

The verifier compares the split data and report with S1, checks public source digests and block orders, and runs the S2, S3 and S4 audits. The reports cover the combined study, the MN5 profiles and TRUBA.

| Manuscript result | Report entry or input |
| --- | --- |
| TRUBA timings, kernel overlap and volume | truba groups and rank, count and volume records in [data/truba](../data/truba/) |
| Placement interaction and sensitivity | m16 and v16 by sequence length, lines beginning with Interaction, Seconds and 95% model interval |
| Planned meshes and early choice | Pairing, screen excess and Table 7 |
| Eight to sixteen GPUs | m8, g8, Weak scaling and Table 8 Gemma |
| Released weights and WikiText-103 | wiki, real change, synthetic change and their paired comparison |
| Qwen 27B paired comparisons | [Placement and workload ratios](replay_qwen27.py) on separate allocations |
| Qwen 27B across systems | b16, b32 and truba at matching GPU counts |
| Figure 4, mean and median step times | S2, figure4_sensitivity.py. Each step uses the maximum time across ranks before aggregation |
| Launch order and Gemma block 4 (Section 5.1) | [Sensitivity checks](sensitivity.py), first launch excess and block medians |
| Profile levels (Table 5) and timing sensitivity (Tables 6 and 7) | sensitivity.txt, profile times and mean versus median contrasts |
| Qwen 27B synthetic comparison (Table 12) | sensitivity.txt, rank zero and per-step maximum across ranks |
| Trial costs (Section 8.3) | sensitivity.txt, discarded runs and estimated updates to recover their cost, including Gemma without block 4 |
| Repeated GPU sets | S2 and S4, reuse.py. Compare equal weight per block with equal weight per distinct GPU set within a series |
| Table 5, profile contrasts | [Exposure by allocation](../data/mn5/nsight-exposure.csv) and [Nsight analysis](replay_nsight.py) |
| Profile and FP32 diagnostics | [Reduced diagnostics](../data/mn5/diagnostics.json) and separate audit outputs |

For a ratio A/B, the signed percentage is 100 times (A/B − 1). A negative value favors A for step time. For the interaction, A and B are the cross-node/local ratios with deferred and early synchronization. Ranges span observed blocks. Intervals are exploratory.

The [MN5 source guide](../mn5/src/) and [TRUBA configurations](../truba/configs/) describe the training programs. For an independent check of the MN5 timing windows and diagnostics, extract [S2](../shard-placement/mn5-audit.zip) and run `python3 -I step_audit.py`. The verifier compares the S2 reference values with the split MN5 data.
