#!/usr/bin/env bash
#SBATCH --job-name=sharded-training
#SBATCH --ntasks-per-node=4
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=16
#SBATCH --time=02:00:00
set -euo pipefail

cd "${SLURM_SUBMIT_DIR:?Submit from the repository root}"
: "${CONTAINER:?Set CONTAINER to the absolute path of the Apptainer image}"
: "${MODEL_DIR:?Set MODEL_DIR to the shared directory containing the Qwen model configuration}"
strategy=${1:?Supply the training strategy}
mode=${2:-timing}
case "$strategy" in
    s1_zero3|s2_zero3_nooverlap|s3_fsdp2|s4_hsdp4|s5_hsdp8|s6_zero2) ;;
    *) echo "Unknown strategy: $strategy" >&2; exit 2 ;;
esac
case "$mode" in timing|profile) ;; *) echo "Use timing or profile" >&2; exit 2 ;; esac
[[ -r "$CONTAINER" && -r "$MODEL_DIR/config.json" && -f configs/common.yaml ]]

# A new directory per allocation keeps separate timing and profile launches distinct.
run_dir="$PWD/results/$strategy/${SLURM_NNODES}n/$mode-${SLURM_JOB_ID}"
mkdir -p "$(dirname "$run_dir")"
mkdir "$run_dir"
hosts=$(scontrol show hostnames "$SLURM_JOB_NODELIST")
export MASTER_ADDR="${hosts%%$'\n'*}"
export MASTER_PORT="${MASTER_PORT:-29500}"
export NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT,COLL
export NCCL_DEBUG_FILE="$run_dir/nccl.%h.%p.log"
export HF_HUB_OFFLINE=1
export TRITON_LIBCUDA_PATH=/.singularity.d/libs
export TRITON_CACHE_DIR="/tmp/triton-cache-${SLURM_JOB_ID}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

runner=(apptainer exec --nv --bind "$PWD:$PWD" --bind "$MODEL_DIR:/model:ro" --pwd "$PWD" "$CONTAINER")
train=(python src/train.py --strategy "$strategy" --config configs/common.yaml --out "$run_dir")
if [[ "$mode" == profile ]]; then
    train=(nsys profile --trace=cuda,nvtx --capture-range=cudaProfilerApi
             --capture-range-end=stop --sample=none --cpuctxsw=none
             -o "$run_dir/nsys_rank%q{SLURM_PROCID}" "${train[@]}")
fi

srun --overlap --ntasks="$SLURM_NNODES" --ntasks-per-node=1 bash -c \
    'exec nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used,power.draw --format=csv,noheader -lms 200 > "$1/nvmon_$(hostname).csv"' _ "$run_dir" &
monitor=$!
trap 'kill "$monitor" 2>/dev/null || true' EXIT
srun --overlap --distribution=block:block --ntasks="$((4 * SLURM_NNODES))" --ntasks-per-node=4 \
    "${runner[@]}" "${train[@]}"
