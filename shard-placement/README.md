# Supplementary material

Each ZIP contains the data, a Python program, field definitions and SHA-256 checksums. Extract each into its own directory and use Python 3.10+ with assertions enabled. All analyses run offline on a CPU.

| Download | Command in the extracted directory | Coverage |
| --- | --- | --- |
| [S1 · Shard placement and system comparisons](shard-evidence.zip) | `python3 -I replay.py` | MN5 and TRUBA condition records, placement effects, timing contrasts, scaling, profiles and memory |
| [S2 · MN5 measurement checks](mn5-audit.zip) | `python3 -I step_audit.py` | Rank timings, physical slot indices, step windows, FP32 errors, loss diagnostics and collective counts |
| [S3 · Nsight Systems profiles](nsight-mn5.zip) | `python3 -I replay_nsight.py` | Exposed NCCL time, overlap and logical collectives for Qwen 9B and Gemma 12B |
| [S4 · Qwen 27B paired measurements](qwen27-paired.zip) | `python3 -I replay_qwen27.py` | Timing arrays, layouts, workload windows and paired changes at 16 GPUs |

The [reproduction guide](../reproduction/) maps the outputs to the study. S2 provides the measurements underlying the MN5 summaries in S1. S1 and S2 share timing allocation labels. S3 covers separate profiling runs. At 4,096 tokens, each model has two node pairings. Qwen 9B pairing 1 uses offline exports of the captured reports. The 2,048-token Qwen 9B profile is an aggregate shared with S1.

From the extracted S2 directory, run `python3 -I sensitivity.py /path/to/archives` with the folder holding all four ZIP files. This checks launch order, the influence of Gemma block 4, trial costs, kernel times and rank aggregation.

For Figure 4, run `python3 -I figure4_sensitivity.py` in the extracted S2 directory. Run `python3 -I reuse.py` separately in S2 and S4 to compare equal weighting by allocation and by distinct GPU set. The labels in each archive are anonymous.
