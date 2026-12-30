# LeKiwi stacking with OpenPI π₀.₅

The adapter targets the JAX training path in OpenPI commit
`215abfb217dbac7d5f1273282331b9b1866c0479`. Use the same checkout and adapter
on Torch and the deployment laptop. Run the commands from the OpenPI checkout.

## Setup on Torch

Copy this directory to `/scratch/$USER/cleaner_pi05/openpi_lekiwi`. Activate
the project environment on a CPU node. The following assumes a private merged
dataset already downloaded under HF_LEROBOT_HOME, and an existing OpenPI uv environment.

```bash
source "/scratch/$USER/cleaner_pi05/env.sh"
export PATH="$HOME/.local/bin:$PATH"
export OPENPI_VIDEO_BACKEND=pyav
cd "$PROJECT/openpi"
python3 "$PROJECT/openpi_lekiwi/install.py" . --repo-id myg2007/stacking_merged_30eps
git diff --check
git status --short
```

The installer adds the adapter to src/openpi/policies, inserts the training entry
in src/openpi/training/config.py, and preserves the earlier decoder edit in
training/data_loader.py or adds the environment variable on a fresh checkout.
Keep these files together with the base commit and dataset_revision.txt. Git diff
alone omits new untracked files, including the policy. Repeating an identical install
is safe. The installer rejects a different existing policy or LeKiwi config.

## CPU checks and normalization

The first call may fetch the public PaliGemma tokenizer. Leave network access
available for this step. PyAV uses the same local recordings as the standalone test.

```bash
export JAX_PLATFORMS=cpu
uv run --frozen python "$PROJECT/openpi_lekiwi/check_lekiwi.py"
uv run --frozen python scripts/compute_norm_stats.py --config-name pi05_lekiwi_stacking_lora
uv run --frozen python "$PROJECT/openpi_lekiwi/check_lekiwi.py" --require-stats
```

Run from the repository root so training and normalization use the same assets.
The stats file is assets/pi05_lekiwi_stacking_lora/<owner>/<dataset>/norm_stats.json.
The default uses all 30 train episodes. For a held-out evaluation split, prepare
the training subset and adapt the check's frame counts and boundary indices before
computing stats. Recompute after changing action semantics or training data.
Avoid --max-frames in this directory because a sample run replaces full statistics.

## Model and commands

Use the JAX trainer with pi05_base, LoRA on both Gemma components, EMA off,
quantile normalization, and discrete state tokens. The batch size is 8 with two
data loader workers. The learning rate warms up over 200 steps to 5e-5 then
decays to 5e-6 over the 5,000-step schedule. Save and retain every 1,000 steps.
W&B is disabled. For a later GPU smoke test in a fresh shell, source env.sh,
export OPENPI_VIDEO_BACKEND=pyav and run from the OpenPI root:

```bash
unset JAX_PLATFORMS
uv run --frozen python scripts/train.py pi05_lekiwi_stacking_lora --exp-name lekiwi_smoke --num-train-steps 5 --log-interval 1
```

For the full job use a fresh experiment name and omit both step overrides.
Preserve the checkpoint's params/ and assets/ together. Keep the same PyAV setting
when computing stats and training. Scratch storage is temporary.

## Deployment contract

The pre-training repack reads observation.images.front, observation.images.wrist,
observation.state, action and the task-derived prompt. The live policy accepts
`{"front": front_rgb, "wrist": wrist_rgb, "state": follower_state, "prompt": instruction}`.
Use RGB HWC uint8 or CHW floats in [0, 1]. Convert raw BGR camera frames to RGB
once if needed. The front image goes to base_0_rgb, the wrist image to
left_wrist_0_rgb. The unused right wrist is masked. Send the training instruction
from meta/tasks.jsonl. The nine state values must match the dataset feature order.

Order: shoulder pan, shoulder lift, elbow flex, wrist flex, wrist roll, gripper,
base x velocity, base y velocity, base yaw velocity. Use calibrated LeRobot values
for the five joints (-100 to 100) and gripper (0 to 100). The first six action
labels are absolute leader targets. The follower's measured state supplies the
first six state inputs. There is no delta conversion. The adapter rejects nonzero
base demonstrations. The normalization script operates on six dimensions before
the standard model transform pads them to 32.

After inverse normalization, policy.infer(obs)["actions"] is [15, 9]. The first
six values are absolute targets and the last three are always zeros. At 30 Hz
the chunk spans 0.5 seconds. Maintain the same calibration, joint limits and
follower target limiter when executing commands. Verify outputs offline before
actuation. The adapter itself never connects to a robot.
