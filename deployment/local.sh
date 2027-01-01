#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
pi="$PWD/.local-stack/openpi"
gpu="$pi/.venv/bin/python"
client="$PWD/.local-stack/controller/bin/python"
export PYTHONPATH="$PWD:$pi/packages/openpi-client/src"
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export OPENPI_DATA_HOME="$PWD/.local-stack/openpi-cache"
samples="$PWD/deployment/stacking-replay.npz"
if [[ ! -f "$samples" ]]; then
    samples="$HOME/.cache/cleaner-baseline/stacking-replay.npz"
fi
case "${1:-replay}" in
    login)
        exec "$gpu" -c 'from huggingface_hub import login; login()' ;;
    server)
        exec "$gpu" -u deployment/serve.py ;;
    offline)
        export HF_HUB_OFFLINE=1
        exec "$gpu" -u deployment/serve.py ;;
    check)
        "$gpu" - <<'PY'
import jax
from deployment.serve import CONFIG
from openpi.training.config import get_config
print(get_config(CONFIG).name, jax.devices())
if jax.default_backend() != "gpu":
    raise SystemExit("JAX needs a CUDA GPU")
PY
        exec "$client" deployment/preflight.py "$samples" ;;
    cameras)
        exec "$client" deployment/preflight.py "$samples" --cameras ;;
    replay)
        exec "$client" deployment/control.py --samples "$samples" ;;
    preview|step|trial)
        if [[ $# -ne 2 ]]; then
            echo "Provide a fresh log name, e.g. bash deployment/local.sh preview preview01.jsonl"
            exit 2
        fi
        "$client" deployment/preflight.py "$samples" --devices
        exec "$client" deployment/control.py --samples "$samples" --mode "$1" --log "$2" ;;
    *)
        echo "Choose login, check, server, offline, cameras, replay, preview, step or trial."
        exit 2 ;;
esac
