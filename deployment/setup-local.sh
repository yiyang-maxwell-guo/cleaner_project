#!/usr/bin/env bash
# Native Ubuntu, NVIDIA GPU. Run from an extracted bundle or repository.
set -euo pipefail
cd "$(dirname "$0")/.."
export GIT_LFS_SKIP_SMUDGE=1
unset VIRTUAL_ENV UV_PROJECT_ENVIRONMENT
for tool in git patch nvidia-smi uv; do
    command -v "$tool" >/dev/null || { echo "Missing $tool. See deployment/LOCAL.md"; exit 1; }
done
nvidia-smi --query-gpu=name,memory.total --format=csv
pi="$PWD/.local-stack/openpi"
client="$PWD/.local-stack/controller"
mkdir -p .local-stack
commit=$(sed -n 's/^COMMIT = "\(.*\)"$/\1/p' deployment/openpi/install.py)
if [[ ! -d "$pi/.git" ]]; then
    git clone --no-checkout https://github.com/Physical-Intelligence/openpi.git "$pi"
    git -C "$pi" checkout --detach "$commit"
fi
if [[ $(git -C "$pi" rev-parse HEAD) != "$commit" ]]; then
    echo "Unexpected OpenPI checkout in $pi"
    exit 1
fi
git -C "$pi" submodule update --init --recursive
uv sync --project "$pi" --python 3.11 --frozen --no-dev
dataset=$("$pi/.venv/bin/python" - <<'PY'
import json
from pathlib import Path
manifest = json.loads(Path("deployment/baseline.sha256.json").read_text())
key, = [k for k in manifest if k.endswith("/norm_stats.json")]
print(key.removeprefix("assets/").removesuffix("/norm_stats.json"))
PY
)
"$pi/.venv/bin/python" deployment/openpi/install.py "$pi" --repo-id "$dataset"
if [[ ! -x "$client/bin/python" ]]; then
    uv venv --python 3.10 "$client"
fi
uv pip install --python "$client/bin/python" -r robot/requirements.txt \
    'websockets==15.0.1' 'msgpack>=1.0,<2'
"$client/bin/python" - <<'PY'
from importlib.metadata import distribution
from pathlib import Path
import subprocess
dist = distribution("lerobot")
if dist.version != "0.3.3":
    raise SystemExit("Expected LeRobot 0.3.3")
target = Path(dist.locate_file("lerobot/robots/lekiwi/lekiwi.py"))
for patch in [Path("robot/lekiwi.patch").resolve(), Path("deployment/wrist.patch").resolve()]:
    args = ["patch", "--batch", "--fuzz=0", "--no-backup-if-mismatch", str(target), "-i", str(patch)]
    if subprocess.run(args + ["--reverse", "--dry-run", "--force"], capture_output=True).returncode:
        subprocess.run(args + ["--forward"], check=True)
compile(target.read_text(), str(target), "exec")
PY
bash deployment/local.sh check
echo 'Ready for Hugging Face login and the first online startup.'
