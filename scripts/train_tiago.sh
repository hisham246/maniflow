#!/bin/bash
# Train the stock ManiFlow 2D or 3D policy on TIAGo real-robot demos (train only; there is no simulator to evaluate in).
# Same workspace and policy configs as scripts/train_eval_robotwin.sh, only the task config differs.
#
# Usage:
#   bash scripts/train_tiago.sh <modality> <zarr_path> <tag> [seed] [gpu_id]
#     modality: pointcloud -> maniflow_pointcloud_policy_robotwin + robotwin_task=tiago_${TASK}_pointcloud
#               image      -> maniflow_image_timm_policy_robotwin + robotwin_task=tiago_${TASK}_image
#     TASK (env): lid (default), pivot or wipe
# Console output is also written to <run_dir>/train_console.log; per-epoch metrics go to
# <run_dir>/logs.json.txt (one JSON line per epoch) and to wandb (offline runs: <run_dir>/wandb).
# Examples (in the maniflow-policy:latest container, with the dataset folder mounted at /data:
#   docker run ... -v ~/tiago_data/maniflow_data/lid_press:/data -v ~/.r3m:/root/.r3m -v <repo>:/root/maniflow):
#   bash scripts/train_tiago.sh pointcloud /data/maniflow_20261217_curated.zarr dec17 0 0
#   bash scripts/train_tiago.sh image      /data/maniflow_20261217_curated.zarr dec17 0 0
# Extra hydra overrides can follow after the first five arguments, e.g. training.num_epochs=500.
# Set DEBUG=True for a short smoke test (wandb offline, few steps).

modality=${1}
zarr_path=${2}
tag=${3}
seed=${4:-0}
gpu_id=${5:-0}
shift 5 2>/dev/null || shift $#

DEBUG=${DEBUG:-False}
TASK=${TASK:-lid}
save_ckpt=True

case "$modality" in
    pointcloud) config_name=maniflow_pointcloud_policy_robotwin; task_name=tiago_${TASK}_pointcloud ;;
    image)      config_name=maniflow_image_timm_policy_robotwin; task_name=tiago_${TASK}_image ;;
    *) echo "Usage: $0 <pointcloud|image> <zarr_path> <tag> [seed] [gpu_id] [hydra overrides...]"; exit 1 ;;
esac
if [[ -z "$zarr_path" || -z "$tag" ]]; then
    echo "Usage: $0 <pointcloud|image> <zarr_path> <tag> [seed] [gpu_id] [hydra overrides...]"; exit 1
fi
zarr_path=$(realpath "$zarr_path")
if [[ ! -d "$zarr_path" ]]; then
    echo "zarr not found: $zarr_path"; exit 1
fi

base_path="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
exp_name=${task_name}-${config_name}-${tag}
run_dir="${base_path}/data/outputs/${exp_name}_seed${seed}"

export TOKENIZERS_PARALLELISM=false
export HYDRA_FULL_ERROR=1
export CUDA_VISIBLE_DEVICES=${gpu_id}

if [ "$DEBUG" = True ]; then wandb_mode=offline; else wandb_mode=${WANDB_MODE:-online}; fi

echo -e "\033[33mConfig: ${config_name}  Task: ${task_name}\033[0m"
echo -e "\033[33mData: ${zarr_path}\033[0m"
echo -e "\033[33mRun dir: ${run_dir}  GPU: ${gpu_id}  wandb: ${wandb_mode}\033[0m"

mkdir -p "${run_dir}"
cd "${base_path}/maniflow/workspace"
"${MANIFLOW_PYTHON:-python}" train_maniflow_robotwin_workspace.py \
    --config-name=${config_name}.yaml \
    robotwin_task=${task_name} \
    robotwin_task.dataset.zarr_path=${zarr_path} \
    hydra.run.dir=${run_dir} \
    training.debug=$DEBUG \
    training.seed=${seed} \
    training.device="cuda:0" \
    exp_name=${exp_name} \
    logging.mode=${wandb_mode} \
    checkpoint.save_ckpt=${save_ckpt} \
    "$@" 2>&1 | tee -a "${run_dir}/train_console.log"
exit ${PIPESTATUS[0]}
