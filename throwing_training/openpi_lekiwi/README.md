# LeKiwi throwing with OpenPI π₀.₅

The adapter targets the JAX training path in OpenPI commit
`215abfb217dbac7d5f1273282331b9b1866c0479`. Use the same checkout and adapter
on Torch and the deployment laptop. Run the commands from the OpenPI checkout.

## Recording on the robot PC

In the same LeRobot environment used for stacking, start the local LeKiwi host
in one terminal and the recorder in another from the cleaner_project root.

```bash
python robot/lekiwi_host_local.py
```

```bash
python -m throwing_training.record_throwing
```

The default instruction is “Pick up all tall trash objects and place them in the garbage bin on the right, preserving other objects.” Set TASK_DESCRIPTION
in record_throwing.py before collecting data if your task differs. Keep the
base stationary. Press Enter to start recording, right arrow to end the episode,
left arrow to redo it and Escape to stop. Recordings go to
~/cleaner_datasets/throwing_demos/. Merge sessions there in recording order,
substituting the actual folder names below.

```bash
python -m throwing_training.merge_sessions SESSION_A SESSION_B --output throwing_merged
```

Upload the merged dataset to your chosen dataset repository and replace
the example repo ID below with its actual ID. Use the same instruction for inference.

## Setup on Torch

Copy this directory to `/scratch/$USER/cleaner_pi05/openpi_lekiwi`. Activate
the project environment on a CPU node. The following assumes a private merged
dataset already downloaded under HF_LEROBOT_HOME, and an existing OpenPI uv environment.

```bash
source "/scratch/$USER/cleaner_pi05/env.sh"
export PATH="$HOME/.local/bin:$PATH"
export OPENPI_VIDEO_BACKEND=pyav
cd "$PROJECT/openpi"
python3 "$PROJECT/openpi_lekiwi/install.py" . --repo-id myg2007/throwing_merged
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
uv run --frozen python scripts/compute_norm_stats.py --config-name pi05_lekiwi_throwing_lora
uv run --frozen python "$PROJECT/openpi_lekiwi/check_lekiwi.py" --require-stats
```

Run from the repository root so training and normalization use the same assets.
The stats file is assets/pi05_lekiwi_throwing_lora/<owner>/<dataset>/norm_stats.json.
Use the throwing training split for normalization. The check samples up to six
frames across the dataset and checks for the exact recorded instruction. Recompute
statistics after changes to the demonstrations or action semantics.
Avoid --max-frames in this directory because a sample run replaces full statistics.

## Model and commands

Both methods use pi05_base, 10,000 steps, batch 16 and 200 warmup steps.
LoRA peaks at 2.5e-5 and full at 5e-6, with cosine decay to 10% of peak.
Repeat normalization and checks for pi05_lekiwi_throwing_full using --config
on the checker. Export METHOD=full or METHOD=lora before submitting torch_train.sh.
For a five-step smoke test:

```bash
unset JAX_PLATFORMS
uv run --frozen python scripts/train.py pi05_lekiwi_throwing_lora --exp-name throwing_smoke --num-train-steps 5 --log-interval 1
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
