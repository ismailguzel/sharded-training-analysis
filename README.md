# Shard placement and replica synchronization in hybrid sharded data parallel training

How does the cost of spanning nodes change when replicas synchronize only at the end of gradient accumulation? This repository contains the code and measurements for a controlled study on **MareNostrum 5 (MN5)** and a comparison of Qwen 27B on **TRUBA and MN5**.

## Computing systems

The [Barcelona Supercomputing Center](https://res2.bsc.es/en/about-res/nodes/marenostrum-5-bsc) hosts MareNostrum 5 in Spain. [TÜBİTAK ULAKBİM](https://ulakbim.tubitak.gov.tr/en/performance-boost-from-our-arf-acc-supercomputers/) operates TRUBA in Türkiye. Table 2 describes the nodes used in the experiments.

| System | Partition and nodes used | GPUs per node | Nominal memory per GPU |
| --- | --- | --- | --- |
| MareNostrum 5 | ACC | 4 NVIDIA H100 | 64 GB |
| TRUBA | ARF-ACC, [kolyoz-cuda](https://docs.truba.gov.tr/1-kaynaklar/arf_acc/arf_acc_kuyruk_bilgisi.html), H200 nodes | 4 NVIDIA H200 | 141 GB |

The Qwen 27B comparison uses the same group layout at 16 and 32 GPUs on both systems. Each contrast compares configurations within a system. Hardware, software and run order vary across sites.

## Reproduce the results offline

From the repository root, use Python 3.10 or higher with the standard library. No GPU, network access, external data or package installation is required.

```sh
python3 -I reproduction/verify.py
python3 -I reproduction/replay.py
python3 -I reproduction/replay_nsight.py
python3 -I reproduction/replay_qwen27.py
python3 -I reproduction/sensitivity.py
```

Verification checks all four [supplements](shard-placement/), source digests, block orders and timing windows. The reports cover timing, memory, scaling and Nsight Systems contrasts. Verification also prints the mean and median comparisons for Figure 3 and the sensitivity to repeated GPU sets.

| Study component | Design | Where to start |
| --- | --- | --- |
| MN5, Qwen 9B and Gemma 12B | Four-GPU shards, two layouts and two replica schedules on 16 H100 GPUs | [MN5 code](mn5/) and [MN5 data](data/mn5/) |
| MN5, scale and workload checks | Four eight-GPU allocations per model and four separate 16-GPU Gemma WikiText-103 allocations | [Designs](mn5/configs/) and [analysis guide](reproduction/) |
| MN5, Nsight Systems | One Qwen 9B allocation at 2,048 tokens and two allocations per model at 4,096 tokens, each with four conditions | [Exposure table](data/mn5/nsight-exposure.csv) and [S3](shard-placement/nsight-mn5.zip) |
| MN5, Qwen 27B | Four HSDP-8 placement blocks and four paired WikiText-103 blocks at 16 GPUs | [Paired analysis](reproduction/replay_qwen27.py) and [S4](shard-placement/qwen27-paired.zip) |
| TRUBA, Qwen 27B | 51 timing launches and 17 separate profiles on 8, 16 and 32 H200 GPUs | [TRUBA code](truba/) and [TRUBA data](data/truba/) |
| Cross-system comparison | Matched Qwen 27B workload at 16 and 32 GPUs, with different allocation designs | [MN5 configuration](mn5/configs/qwen27.json) and [metric definitions](data/) |

Deferral reduced the cross-node to local step-time ratio in all 16 complete HSDP-4 placement blocks. The magnitude for Gemma at 4,096 tokens is sensitive to one allocation. The eight-GPU comparisons cover only local sharding. DeepSpeed ZeRO-3 communication overlap and replica synchronization in PyTorch are different interventions.

## Scope and citation

The [data guide](data/) defines the measurement windows and exclusions. The [reproduction guide](reproduction/) maps outputs to the manuscript. [CITATION.cff](CITATION.cff) describes this software. Record the Git commit with any derived analysis.

Run `python3 -I truba/analysis/analyze.py` for the [TRUBA measurements](data/truba/truba-measurements.zip). This report uses the same TRUBA launches as the combined analysis. Count each launch once.

The public files exclude training text, model weights, raw profiler databases, scheduler logs, private paths and physical device identifiers. Reanalysis of the recorded values is independent of GPU execution. New measurements require local cluster configuration and appropriate model and data access.
