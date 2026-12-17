#!/usr/bin/env bash
# Run from a Linux checkout with the project's training environment activated.
set -euo pipefail
cd "$(dirname "$0")/.."
umask 077
if [[ -z "${VIRTUAL_ENV:-}" && -f .venv/bin/activate ]]; then
    source .venv/bin/activate
fi
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export PYTHONUNBUFFERED=1
mkdir -p outputs
log=outputs/printed-sweep.log
if [[ "${1:-}" != --worker ]]; then
    command -v flock >/dev/null
    exec 9>outputs/printed-sweep.lock
    flock -n 9 || { echo "Printed sweep already running in this checkout" >&2; exit 1; }
    nohup bash scripts/start_printed_sweep.sh --worker >>"$log" 2>&1 </dev/null &
    echo "Launcher PID $! — check startup with tail -f $log"
    exit 0
fi

echo "Starting printed Stage 1A sweep $(date -Is)"
trap 'echo "Printed sweep exited with status $? at $(date -Is)"' EXIT
python - <<'PY'
import torch
import wandb
from tracking import load_env
load_env()
if torch.cuda.device_count() != 1 or not torch.cuda.is_bf16_supported():
    raise SystemExit("Select one BF16-capable GPU with CUDA_VISIBLE_DEVICES")
print(torch.cuda.get_device_name(), torch.cuda.mem_get_info())
if not wandb.login(verify=True):
    raise SystemExit("Set WANDB_API_KEY in .env or run wandb login")
PY
if ! python -c "import importlib.util, sys; sys.exit(importlib.util.find_spec('bitsandbytes') is None)"; then
    python -m pip install 'bitsandbytes==0.45.5'
fi
args=(--plan screen --prepare-data)
if ! python -c 'import flash_attn' 2>/dev/null; then
    args+=(--eager)
fi
python -m scripts.stage1a_sweep "${args[@]}"
