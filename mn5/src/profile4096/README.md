# Qwen 9B and Gemma 12B profiles at 4,096 tokens

The measurement program [qwen9_p5.py](qwen9_p5.py) uses the sibling [mesh module](qwen9_mesh.py) and the shared [pilot layouts](../plan.py). See the [MN5 environment](../../README.md) for the Python search path and distributed variables. The model, node list and output arguments are local paths. Set `--length 4096`, select `--family qwen9` or `--family gemma12`, specify `--layout-block 1` or `2`, and use `--case` for each condition.

| Model | Layout | Ordered cases | Node pairs |
| --- | --- | --- | --- |
| Qwen 9B | 1 | X-D, L-E, L-D, X-E | (0,1) and (2,3) |
| Qwen 9B | 2 | X-E, L-D, L-E, X-D | (0,2) and (1,3) |
| Gemma 12B | 1 | X-D, L-E, L-D, X-E | (0,1) and (2,3) |
| Gemma 12B | 2 | X-E, L-D, L-E, X-D | (0,2) and (1,3) |

Each allocation has four nodes with four GPUs each. Capture the CUDA profiler range on all ranks with Nsight Systems. Steps 5 and 6 are inside that range. Step 7 counts logical operations outside the capture. Step indices start at zero.

For private trace directories, the [trace reader](../../analysis/qwen27_nsys_summary.py) reduces each SQLite export with summarize_trace. Supply order.txt at the allocation root, plus training.json and nsys_rank0.json through nsys_rank15.json in each condition directory. Run `python3 -I qwen9_p5_summary.py ROOT --layout-block B --length 4096` with the appropriate root and layout number.

For public data, run `python3 -I reproduction/replay_nsight.py` from the repository root. [S3](../../../shard-placement/nsight-mn5.zip) contains the rank summaries, design matrices, group lists and per-microstep logical operation records.
