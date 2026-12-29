# Shard placement and replica synchronization in hybrid sharded data parallel training

How does the cost of spanning nodes change when replicas synchronize only at the end of gradient accumulation? This repository contains the code and measurements for a controlled study on **MareNostrum 5 (MN5)** and a comparison of Qwen 27B on **TRUBA and MN5**.

## Reproduce the results offline

From the repository root, use Python 3.10 or later with the standard library. No GPU, network access, external data or package installation is required.

```sh
python3 -I reproduction/verify.py
python3 -I reproduction/replay.py
```

The first command checks source versions, block orders, data integrity and agreement with the paper supplement. The second prints the full report. For a smaller download, extract [Supplementary material S1](shard-placement/shard-evidence.zip) and run `python3 -I replay.py` in the extracted directory.

| Study component | Design | Where to start |
| --- | --- | --- |
| MN5, Qwen 9B and Gemma 12B | Four-GPU shards, two layouts and two replica schedules on 16 H100 GPUs | [MN5 code](mn5/) and [MN5 data](data/mn5/) |
| MN5, scale and workload checks | Four eight-GPU allocations per model and four separate 16-GPU Gemma WikiText-103 allocations | [Designs](mn5/configs/) and [analysis guide](reproduction/) |
| TRUBA, Qwen 27B | 51 timing launches and 17 separate profiles on 8, 16 and 32 H200 GPUs | [TRUBA code](truba/) and [TRUBA data](data/truba/) |
| Cross-system comparison | Matched Qwen 27B workload at 16 and 32 GPUs, with different allocation designs | [MN5 configuration](mn5/configs/qwen27.json) and [metric definitions](data/) |

Deferral reduced the cross-node to local step-time ratio in all 15 complete placement blocks. The magnitude for Gemma at 4,096 tokens is sensitive to one allocation. The eight-GPU comparisons cover only local sharding. DeepSpeed ZeRO-3 communication overlap and replica synchronization in PyTorch are different interventions.

## Scope and citation

The [data guide](data/) defines the measurement windows and exclusions. The [reproduction guide](reproduction/) maps outputs to the manuscript. [CITATION.cff](CITATION.cff) describes this software. Record the Git commit with any derived analysis.

The earlier TRUBA-only study has its own [archive](data/truba/legacy-truba.zip) and command, `python3 -I truba/analysis/analyze.py`. Its observations overlap with the combined study and should not be counted twice.

The public files exclude training text, model weights, raw profiler databases, scheduler logs, private paths and physical device identifiers. Reanalysis of the recorded values is independent of GPU execution. New measurements require local cluster configuration and appropriate model and data access.
