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

Each command prints JSON. Use one block per allocation, run its conditions in the listed order and launch a fresh process group per condition. The historical 4,096-token v16 block 3 is incomplete. Keep its five surviving records out of estimates.

| Series | Entry point | Inputs specific to this version |
| --- | --- | --- |
| m16 | [Qwen 9B](src/m16/qwen9_m16.py) | 16 GPUs, 2,048 or 4,096. This version takes no family flag |
| v16 | [Gemma 12B](src/v16/qwen9_m16.py) | Same planned orders and layouts, with `--family gemma12` |
| m8, g8 | [Scale checks](src/m8/qwen9_m16.py) | Eight GPUs, 4,096. Set `--family qwen9` or `--family gemma12` |
| wiki | [Gemma WikiText timing](src/wiki/gemma12_wikitext_timing.py) | 16 GPUs, 4,096. See [input preparation](configs/) |
| b16, b32 | [Qwen 27B](src/train.py) | 16 or 32 GPUs. See [strategies and orders](configs/qwen27.json) |

## Measurement environment

GPU source files are preserved for inspection and controlled reruns. Distributed execution requires CUDA, NCCL and one process per GPU. Preflights recorded Python 3.12.3, NVIDIA PyTorch 26.06 and Transformers 5.14.1. The measurement code uses FSDP2, including ordered groups and replica-only all-reduce control. Other dependencies include PyYAML, DeepSpeed for ZeRO, and NumPy, PyArrow and safetensors for the text and checkpoint paths. [Version records](../data/versions.json) distinguish preflights from exact run environments.

The pilot, m16, v16, m8 and wiki directories contain different historical files with identical basenames. Execute the chosen file directly so that Python resolves sibling imports first. Add only shared helpers to the search path.

```sh
export PYTHONPATH="$PWD/src"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
```

The site launcher supplies MASTER_ADDR, MASTER_PORT, SLURM_PROCID, SLURM_LOCALID, SLURM_NTASKS and SLURMD_NODENAME. Each nodes.txt must list allocated nodes in physical slot order, one per line. Keep output directories private because new runs record host and device information.

For m16, v16, m8 and g8, save a single block from [block.py](configs/block.py) as design.json. The per-process arguments are `--model MODEL_DIR --nodes NODES_FILE --design DESIGN_JSON --case CASE --output CASE_JSON` plus the applicable family flag. Use the model directory containing the pinned config.json. The measurement uses synthetic inputs and random initialization. Each result file is written by rank zero. [Eight-GPU validation](src/m8/mn5_extra_design.py) also expects case-status.tsv with a header and one case and PASS field per row in block order.

For b16 and b32, [common.yaml](configs/common.yaml) expects the Qwen3.6-27B configuration at /model/Qwen3.6-27B. Only the machine-specific model path was replaced. The per-process arguments are `--strategy STRATEGY --config configs/common.yaml --out OUTPUT`. Use a strategy from qwen27.json. The script records setup memory, resets the peak allocator counters and logs rank-zero step boundaries. DeepSpeed overlap is independent of the replica schedule in m16 and v16.

## Diagnostics and version boundaries

[Profile readers and validation tools](analysis/) work on original run directories. [Pilot code](src/pilot/) includes the reduced Qwen check and the P5 collective audit. The Gemma compatibility check uses [gemma12_dist.py](src/gemma12_dist.py) with `--helpers src/pilot`. gemma31_shard.py provides shared tensor-loading helpers. Code paths for other model sizes supply no measurements to this release.

The [source manifest](configs/provenance.json) separates each series by its input hashes. A matching digest identifies the source supplied to a launch. It cannot certify historical rank placement, numerical agreement across all BF16 updates or replay the original system load.
