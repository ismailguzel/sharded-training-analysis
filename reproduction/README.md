# Reproduce the paper

Run these commands from the repository root with Python 3.10+ and assertions enabled.

```sh
python3 -I reproduction/verify.py
python3 -I reproduction/replay.py > report.txt
python3 -I truba/analysis/analyze.py > earlier-truba.txt
```

The first command checks the split data against the frozen S1 ZIP, verifies recorded source digests, checks every block order and compares the complete report with the original offline analysis. It uses temporary storage and never requests a GPU. The second command computes the combined results. The third produces the earlier TRUBA-only report.

| Manuscript result | Report entry or input |
| --- | --- |
| TRUBA timings, kernel overlap and volume | truba groups and rank, count and volume records in [data/truba](../data/truba/) |
| Placement interaction and sensitivity | m16 and v16 by sequence length, lines beginning with Interaction, Seconds and 95% model interval |
| Planned meshes and early choice | Pairing, screen excess and Table 7 |
| Eight to sixteen GPUs | m8, g8, Weak scaling and Table 8 Gemma |
| Released weights and WikiText-103 | wiki, real change, synthetic change and their paired comparison |
| Qwen 27B across systems | b16, b32 and truba at matching GPU counts |
| Profile and FP32 diagnostics | [Reduced diagnostics](../data/mn5/diagnostics.json) and separate audit outputs |

For a ratio A/B, the signed percentage is 100 times (A/B − 1). A negative value favors A for step time. For the interaction, A and B are the cross-node/local ratios with deferred and early synchronization. Ranges span observed blocks. Intervals are exploratory.

[Implementation excerpts](implementation.txt) preserve the inspection copy used in the paper. For the recovered measurement versions see [the MN5 provenance record](../mn5/configs/provenance.json). A source digest does not recover the runtime state of any process group.

The two legacy commands remain available through [analyze.py](../analyze.py) and [the old replay entry point](../shard-placement/evidence/replay.py).
