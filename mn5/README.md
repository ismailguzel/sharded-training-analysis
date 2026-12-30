# MareNostrum 5

The MN5 experiments used four H100 GPUs per node. For offline analysis use [the combined replay](../reproduction/) and [the MN5 records](../data/mn5/). All commands below assume the working directory is `mn5/`. Only the design and validation tools can run on the CPU without the training stack.

## Select a timing block

```sh
python3 -I configs/block.py m16 2048 1
python3 -I configs/block.py v16 4096 4
python3 -I configs/block.py g8 4096 2
python3 -I configs/block.py wiki 4096 3
python3 -I configs/block.py b32 4096 4
```

Each command prints JSON. Use one block per allocation, run its conditions in the listed order and launch a fresh process group per condition. The seven conditions in v16-16-4096-3 share a single allocation. Five cases in v16-16-4096-3x belong to a separate, excluded allocation.

| Series | Entry point | Inputs |
| --- | --- | --- |
| m16 | [Qwen 9B](src/m16/qwen9_m16.py) | 16 GPUs, 2,048 or 4,096. Omit the family flag |
| v16 | [Gemma 12B](src/v16/qwen9_m16.py) | Same planned orders and layouts, with `--family gemma12` |
| m8, g8 | [Scale checks](src/m8/qwen9_m16.py) | Eight GPUs, 4,096. Set `--family qwen9` or `--family gemma12` |
| wiki | [Gemma WikiText timing](src/wiki/gemma12_wikitext_timing.py) | 16 GPUs, 4,096. See [input preparation](configs/) |
| b16, b32 | [Qwen 27B](src/train.py) | 16 or 32 GPUs. See [strategies and orders](configs/qwen27.json) |

## Measurement environment

Distributed execution requires CUDA, NCCL and one process per GPU. Preflights recorded Python 3.12.3, NVIDIA PyTorch 26.06 and Transformers 5.14.1. The measurement code uses FSDP2, including ordered groups and replica-only all-reduce control. Other dependencies include PyYAML, DeepSpeed for ZeRO, and NumPy, PyArrow and safetensors for the text and checkpoint paths. [Version records](../data/versions.json) distinguish preflights from exact run environments.

Each [experiment directory](src/) contains the helper modules for its model and mesh. Execute the chosen file directly so that Python resolves sibling imports first. Add only shared helpers to the search path.

```sh
export PYTHONPATH="$PWD/src"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
```

The site launcher supplies MASTER_ADDR, MASTER_PORT, SLURM_PROCID, SLURM_LOCALID, SLURM_NTASKS and SLURMD_NODENAME. Each nodes.txt must list allocated nodes in physical slot order, one per line. Keep output directories private because new runs record host and device information.

For m16, v16, m8 and g8, save a single block from [block.py](configs/block.py) as design.json. The per-process arguments are `--model MODEL_DIR --nodes NODES_FILE --design DESIGN_JSON --case CASE --output CASE_JSON` plus the applicable family flag. Use the model directory containing the pinned config.json. The measurement uses synthetic inputs and random initialization. Each result file is written by rank zero. [Eight-GPU validation](src/m8/mn5_extra_design.py) also expects case-status.tsv with a header and one case and PASS field per row in block order.

For b16 and b32, [common.yaml](configs/common.yaml) expects the Qwen3.6-27B configuration at /model/Qwen3.6-27B. Set the path to the local model mount. The per-process arguments are `--strategy STRATEGY --config configs/common.yaml --out OUTPUT`. Use a strategy from qwen27.json. The script records setup memory, resets the peak allocator counters and logs rank-zero step boundaries. DeepSpeed overlap is independent of the replica schedule in m16 and v16.

## Diagnostics and source identity

[Profile readers and validation tools](analysis/) work on per-run files. [Pilot code](src/pilot/) includes the reduced Qwen check and the P5 collective audit. The Gemma compatibility check uses [gemma12_dist.py](src/gemma12_dist.py) with `--helpers src/pilot`. gemma31_shard.py provides shared tensor-loading helpers. The timing results cover 9B, 12B and 27B models.

The [source manifest](configs/provenance.json) separates each series by its input hashes. The [S2 audit](../shard-placement/mn5-audit.zip) includes physical slot indices for 29 allocations and group membership for the 2,048-token Qwen profile. Endpoint losses provide a limited BF16 diagnostic.

The [4,096-token profile code](src/profile4096/) covers Qwen 9B and Gemma 12B. The [S3 analysis](../reproduction/replay_nsight.py) compares kernel exposure and checks the logical collectives of each schedule.

## Qwen 27B paired comparisons

For the placement trial, generate each design with `python3 -I src/m8/mn5_extra_design.py design qwen27 16 1` using block numbers 1 through 4. Run [the placement harness](src/m8/qwen9_m16.py) with `--family qwen27` and the design and case arguments above. L spans two nodes and X spans four.

For the paired workload use [the WikiText harness](src/wiki27/gemma12_wikitext_timing.py) with `--family qwen27 --model-dir MODEL_DIR --inputs INPUTS --output OUTPUT --block BLOCK --workload WORKLOAD --strategy STRATEGY`. Use the [released weights manifest](configs/manifests/Qwen3.6-27B-weights.json) as model.json in OUTPUT and the packing manifest as wikitext.json. The reader uses qwen9.train.u32. Follow the four real/synthetic and HSDP8-E/FSDP2 orders in designs.json in [S4](../shard-placement/qwen27-paired.zip). The rank timing statistic differs from b16 and b32.
