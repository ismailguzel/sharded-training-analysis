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
| Table 2, computing systems | [Node specifications and facility links](../README.md#computing-systems) |
| Figure 1, physical placement | S2, slots.json and the replica membership checks in verify.py |
| Tables 3–4 and Figure 2, placement effects | report.txt, m16 and v16 by sequence length. See Interaction, Seconds and 95% model interval |
| Section 4.1, launch order and Gemma block 4 | [Sensitivity checks](sensitivity.py), first launch excess and block medians |
| Table 5, profiling | [Exposure by allocation](../data/mn5/nsight-exposure.csv), [profile contrasts](replay_nsight.py) and kernel times in sensitivity.txt |
| Figure 3, mean and median step times | S2, figure3_sensitivity.py. Each step uses the maximum time across ranks before aggregation |
| Tables 6–7, strategy choice and mesh screening | report.txt, pairing and screen excess. See sensitivity.txt for mean versus median contrasts |
| Table 8, eight to sixteen GPUs | report.txt, m8, g8, Weak scaling and Table 8 Gemma |
| Table 9, Gemma on WikiText-103 | report.txt, wiki, real change, synthetic change and their paired comparison |
| Table 10, Qwen 27B | [Placement and workload ratios](replay_qwen27.py) on separate allocations. See sensitivity.txt for rank zero and per-step maximum across ranks |
| Table 11 and Figure 4, TRUBA | truba.txt and the rank, count and volume records in [data/truba](../data/truba/) |
| Tables 12–13, Qwen 27B across systems | report.txt, b16, b32 and truba at matching GPU counts |
| Section 5.2, trial costs | sensitivity.txt, discarded runs and estimated updates to recover their cost, including Gemma without block 4 |
| Appendix A, TRUBA sensitivity | [TRUBA analysis](../truba/analysis/analyze.py) and the run times in report.txt |
| Appendix B, numerical checks | [Reduced diagnostics](../data/mn5/diagnostics.json) and S2, step_audit.py |
| Repeated GPU sets | S2 and S4, reuse.py. Compare equal weight per block with equal weight per distinct GPU set within a series |

For a ratio A/B, the signed percentage is 100 times (A/B − 1). A negative value favors A for step time. For the interaction, A and B are the cross-node/local ratios with deferred and early synchronization. Ranges span observed blocks. Intervals are exploratory.

The [MN5 source guide](../mn5/src/) and [TRUBA configurations](../truba/configs/) describe the training programs. For an independent check of the MN5 timing windows and diagnostics, extract [S2](../shard-placement/mn5-audit.zip) and run `python3 -I step_audit.py`. The verifier compares the S2 reference values with the split MN5 data.
