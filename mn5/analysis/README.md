# MN5 analysis tools

Use [the combined replay](../../reproduction/) for the public tables. The tools in this folder expect per-run input files.

| Tool | Input and purpose |
| --- | --- |
| [validate_qwen.py](validate_qwen.py) | Run directory, strategy, step count and world size. Checks the parent node inventory, rank-zero events, setup and training memory, step boundaries and the 60 retained updates for an 80-step run |
| [qwen27_nsys_summary.py](qwen27_nsys_summary.py) | A single exported SQLite trace or a complete 16-GPU two-strategy profile directory. Uses the sibling [interval reader](overlap_from_nsys.py) |
| [qwen9_p5_summary.py](qwen9_p5_summary.py) | Four case directories with training.json and per-rank summaries, plus order.txt. Checks the two profiled steps and separate logical collective audit |
| [summarize_nvmon.py](summarize_nvmon.py) | Matches device samples to rank-zero timestamp windows for one run |

The Qwen P5 profile uses steps 5 and 6 with audit step 7. The short 27B profile uses steps 10 and 11. Both use zero-based step numbers. These diagnostic runs are separate from the timing blocks. Physical identifiers from new runs should remain private.

For the 4,096-token runs use the [Qwen and Gemma profile reader](../src/profile4096/qwen9_p5_summary.py) with the layout number from the [profile design](../src/profile4096/). The public [S3 analysis](../../reproduction/replay_nsight.py) runs without Nsight Systems or GPUs.
