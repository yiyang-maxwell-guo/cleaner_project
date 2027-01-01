#!/usr/bin/env bash
#SBATCH --job-name=lekiwi-sweep
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --partition=h200_public
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --output=sweeping-%j.log

# Run inside an interactive GPU allocation or submit with sbatch --account=...
set -eo pipefail
umask 077
source "/scratch/$USER/cleaner_pi05/env.sh"
set -u
cd "$PROJECT/openpi"
export PATH="$HOME/.local/bin:$PATH"
export OPENPI_VIDEO_BACKEND=pyav
unset JAX_PLATFORMS JAX_PLATFORM_NAME
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.9
export OMP_NUM_THREADS=1
export PYTHONUNBUFFERED=1
export PYTHONFAULTHANDLER=1

# Use the same standalone headless OpenCV overlay as the CPU normalization job.
cv_version=$(.venv/bin/python -c 'from importlib.metadata import version; print(version("opencv-python"))')
cv_dir="$PROJECT/overlays/opencv-headless-$cv_version"
if [[ -d "$cv_dir/cv2" ]]; then
    export PYTHONPATH="$cv_dir${PYTHONPATH:+:$PYTHONPATH}"
fi

method=${METHOD:-lora}
[[ "$method" == lora || "$method" == full ]] || exit 2
config=pi05_lekiwi_sweeping_${method}
mode=${1:-smoke}
experiment=${2:-sweeping_smoke_${SLURM_JOB_ID:?Run inside a Slurm job}}
if [[ ! "$experiment" =~ ^[a-zA-Z0-9_-]+$ ]]; then
    echo "Use a simple experiment name." >&2
    exit 1
fi
run_dir="$PROJECT/checkpoints/$config/$experiment"
args=("$config" --exp-name "$experiment" --checkpoint-base-dir "$PROJECT/checkpoints")
case "$mode" in
    smoke) args+=(--num-train-steps 5 --log-interval 1); last=4 ;;
    train) last=9999 ;;
    resume)
        if ! compgen -G "$run_dir/[0-9]*/train_state" >/dev/null; then
            echo "No training checkpoint found in $run_dir" >&2
            exit 1
        fi
        args+=(--resume)
        last=9999 ;;
    *) echo "Usage: torch_train.sh smoke | train NAME | resume NAME" >&2; exit 2 ;;
esac
if [[ "$mode" != resume && -e "$run_dir" ]]; then
    echo "Already exists: $run_dir. Choose a new name or resume an interrupted run." >&2
    exit 1
fi

mkdir -p "$PROJECT/logs"
prefix="$PROJECT/logs/${experiment}-${SLURM_JOB_ID}"
echo "Experiment: $experiment"
echo "Checkpoint directory: $run_dir"
echo "Logs: $prefix"
git rev-parse HEAD
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
uv run --frozen python - <<'PY'
import cv2
import jax
print("OpenCV:", cv2.__file__)
print("JAX devices:", jax.devices())
if jax.default_backend() != "gpu" or jax.device_count() != 1:
    raise SystemExit("Expected exactly one visible JAX GPU.")
PY

nvidia-smi --query-gpu=timestamp,name,utilization.gpu,memory.used,memory.total --format=csv -l 10 > "$prefix-gpu.csv" &
monitor=$!
trap 'kill "$monitor" 2>/dev/null || true' EXIT
uv run --frozen python scripts/train.py "${args[@]}" 2>&1 | tee "$prefix.log"

.venv/bin/python - "$run_dir/$last" "$prefix.log" "$mode" <<'PY'
import math
from pathlib import Path
import re
import sys

import orbax.checkpoint as ocp
from openpi.training import config

checkpoint, log, mode = sys.argv[1:]
checkpoint = Path(checkpoint)
cfg = config.get_config(checkpoint.parents[1].name)
stats = checkpoint / "assets" / cfg.data.repo_id / "norm_stats.json"
if not stats.is_file() or not (checkpoint / "train_state").is_dir():
    raise SystemExit(f"Missing checkpoint statistics or training state: {checkpoint}")
with ocp.PyTreeCheckpointer() as reader:
    if "params" not in reader.metadata(checkpoint / "params"):
        raise SystemExit("Checkpoint has no policy parameters")
losses = {}
for step, loss in re.findall(r"Step (\d+): [^\r\n]*?\bloss=([^,\s]+)", Path(log).read_text()):
    if not math.isfinite(float(loss)):
        raise SystemExit(f"Non-finite loss at step {step}")
    losses[int(step)] = float(loss)
if mode == "smoke" and set(losses) != set(range(5)):
    raise SystemExit(f"Expected five logged steps. Found: {losses}")
if not losses:
    raise SystemExit("No loss values found. Inspect the training log.")
print(f"PASS: {len(losses)} finite loss reports, checkpoint metadata and normalization file at {checkpoint}")
PY
