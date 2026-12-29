# TRUBA

The TRUBA campaign measured the Qwen3.6-27B text model on 8, 16 and 32 H200 GPUs, with four GPUs per node. It supplies the earlier TRUBA results and the baseline for the later comparison with MareNostrum 5.

## Reproduce the results

From the repository root, use Python 3.10+ with the standard library.

```sh
python3 -I reproduction/replay.py
python3 -I truba/analysis/analyze.py
```

The combined report includes the 27B comparison and the matched-node sensitivity checks. The second command reads the [earlier TRUBA archive](../data/truba/legacy-truba.zip) and reproduces its configuration table, ZeRO-3 overlap contrasts and three pooled volume fits. An optional positional argument selects a different copy of that archive.

## Measurement code

The [training loop](src/train.py) and [configuration matrix](configs/) cover 17 strategy and GPU-count combinations. Each cell used three separate timing allocations and one accepted profile. The [public data](../data/truba/) contain 51 timing launches and 17 separate profiles. Pairing by launch index would create artificial matches.

TRUBA used synthetic tokens, random initialization, BF16, activation checkpointing and AdamW. The recorded stack included the NVIDIA PyTorch 26.06 image, Transformers 5.14.1, DeepSpeed 0.19.2 and Flash Linear Attention 0.5.1. Exact per-launch versions are incomplete. GPU execution also requires CUDA, NCCL and PyYAML. Trace collection uses Nsight Systems.

For measurements the working directory is now `truba/`, containing src and configs. The [existing site example](../slurm/run_cell.sbatch) is unchanged and resolves paths relative to the submission directory. It expects CONTAINER and MODEL_DIR to be shared absolute paths, and mounts the model configuration at /model. The GPU program takes `--strategy STRATEGY --config configs/common.yaml --out OUTPUT`. Use site-specific configuration for any new run. No scheduler access is needed to reproduce the paper.

The historical TRUBA code records the peak including setup. The [MN5 variant](../mn5/src/train.py) resets the counters after setup and records wall-clock boundaries. The same Qwen workload allows a comparison of system-level rankings. Architecture, interconnect and runtime variations remain confounded.

See [analysis tools](analysis/) for processing new traces and timing records.
