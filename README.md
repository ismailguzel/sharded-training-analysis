# Communication in sharded language model training

Training and measurement code for *Communication volume, overlap, and iteration time in sharded language model training*.

For the subsequent MareNostrum 5 and TRUBA study, see [Shard placement and replica synchronization](shard-placement/). It has a separate analysis script and data supplement.

## Reproduce the main results

With Python 3.10 or later, run:

```shell
python3 analyze.py
```

The script reads the bundled [Supporting Data S1](data/Supporting-Data-S1.zip) using the Python standard library. It reproduces the main configuration table, the ZeRO-3 overlap-setting timing contrasts, and three pooled volume–time fits. The four CSV files describe 51 unprofiled timing launches and 17 separately collected profiles. The archive's README defines their columns and units. An optional positional argument selects another copy of the archive.

## Training configurations

The shared training loop is in [src/train.py](src/train.py). [configs/common.yaml](configs/common.yaml) sets the sequence length to 4096, micro-batch size to one, gradient accumulation to eight and the iteration count to 80. The model is initialized from the text configuration of Qwen3.6-27B. Inputs are synthetic tokens generated separately on each rank. The container reads the model configuration from the directory mounted at `/model`.

| Strategy argument | Runtime and sharding | GPUs in the study |
| --- | --- | --- |
| `s1_zero3` | DeepSpeed ZeRO-3, communication overlap enabled | 8, 16, 32 |
| `s2_zero3_nooverlap` | DeepSpeed ZeRO-3, communication overlap disabled | 8, 16, 32 |
| `s3_fsdp2` | PyTorch FSDP2, full-world shard group | 8, 16, 32 |
| `s4_hsdp4` | PyTorch HSDP, four ranks per shard group | 8, 16, 32 |
| `s5_hsdp8` | PyTorch HSDP, eight ranks per shard group | 16, 32 |
| `s6_zero2` | DeepSpeed ZeRO-2, communication overlap enabled | 8, 16, 32 |

The three DeepSpeed configurations are the JSON files in `configs/`. PyTorch's full and hybrid configurations are defined by the device meshes in `setup_fsdp` in the training script. The study used four H200 GPUs per node, NVIDIA PyTorch 26.06-py3 (torch 2.13.0a0+8145d630e8.nv26.6.54250401), Transformers 5.14.1, DeepSpeed 0.19.2, and Flash Linear Attention 0.5.1.

## Example Slurm launch

The example expects Slurm, an NVIDIA GPU runtime, Apptainer, and shared access to the repository, the container image and the Qwen configuration directory. Nsight Systems is used inside the image for profile launches. Set `CONTAINER` and `MODEL_DIR` to absolute paths on your cluster. Submit from the repository root. For example, the following commands request separate timing and profile allocations at 16 GPUs:

```shell
export CONTAINER=/path/to/training-image.sif
export MODEL_DIR=/path/to/Qwen3.6-27B
sbatch --nodes=4 slurm/run_cell.sbatch s1_zero3 timing
sbatch --nodes=4 slurm/run_cell.sbatch s1_zero3 profile
```

The launcher writes to `results/<strategy>/<nodes>n/<mode>-<job-id>/`. Each rank writes an NCCL log. Rank zero writes the iteration timings. For each timing launch, take the mean over iterations 10–39 and 50–79. The study used three timing launches per configuration and GPU count. Each accepted profile captured iterations 40–49.

## Process a new profile

Set `run_dir` to the profile launch directory and `ranks` to its GPU count. To recover collective counts by operation, NCCL data type and communicator size:

```shell
python3 analysis/count_nccl.py "$run_dir" --ranks "$ranks" > "$run_dir/collective-counts.json"
```

To export per-rank Nsight reports and calculate kernel overlap, use a shell with the matching Nsight Systems CLI:

```shell
for report in "$run_dir"/*.nsys-rep; do
    nsys export --type sqlite -o "${report%.nsys-rep}.sqlite" "$report"
done
python3 analysis/overlap_from_nsys.py "$run_dir"
```

Each `overlap_rank*.json` reports the union of NCCL kernel intervals, its overlap with non-NCCL kernels, and exposed communication. Data S1 contains the reduced measurements used in the paper. The original per-rank log streams and binary captures remain with the computing facility.
