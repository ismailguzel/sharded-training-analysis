# Supplementary material

Each ZIP contains the data, a Python program, field definitions and SHA-256 checksums. Extract each into its own directory and use Python 3.10+ with assertions enabled. Both analyses run offline on a CPU.

| Download | Command in the extracted directory | Coverage |
| --- | --- | --- |
| [S1 · Shard placement and system comparisons](shard-evidence.zip) | `python3 -I replay.py` | MN5 and TRUBA condition records, placement effects, timing contrasts, scaling, profiles and memory |
| [S2 · MN5 measurement checks](mn5-audit.zip) | `python3 -I step_audit.py` | Rank timings, physical slot indices, step windows, FP32 errors, loss diagnostics and collective counts |

The [reproduction guide](../reproduction/) maps the outputs to the study. S2 provides the measurements underlying the MN5 summaries in S1. Both use the same allocation labels.
