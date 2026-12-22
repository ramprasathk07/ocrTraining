#!/usr/bin/env bash
# Score the original model and 5 evenly spaced checkpoints (always the newest) of one run on
# held-out data. Safe while training runs on another GPU; a rerun reuses finished checkpoints.
#
#   CUDA_VISIBLE_DEVICES=1 bash scripts/eval_checkpoints.sh outputs/runs/stage1a_ready_a100
#
# Scores: outputs/eval/1a_checkpoints/report_dev.json. Extra arguments go to `python -m evaluation`.
set -euo pipefail
cd "$(dirname "$0")/.."
run=${1:?usage: eval_checkpoints.sh RUN_FOLDER [evaluation arguments]}
shift
export HF_HUB_OFFLINE=1                        # training already cached the base model
export WANDB_API_KEY= MLFLOW_TRACKING_URI=     # local JSON only

# adapter_config.json is written after the weights, so a half-saved checkpoint is not picked
mapfile -t all < <(printf '%s\n' "$run"/checkpoint-*/adapter_config.json | sort -V)
[[ -f "${all[0]}" ]] || { echo "no checkpoints in $run" >&2; exit 1; }
n=${#all[@]} k=5
((n < k)) && k=$n
args=(--checkpoint start)
for ((i = 1; i <= k; i++)); do
    args+=(--checkpoint "$(dirname "${all[$(((i * n + k - 1) / k - 1))]}")")
done
echo "${args[@]}"
python -m evaluation --config configs/eval/1a_checkpoints.toml "${args[@]}" "$@"
