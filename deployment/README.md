# Task 1 stacking baseline

The private checkpoint and exact revision are pinned in serve.py. Preserve training state on Torch. The 17 SHA-256 digests cover the JAX parameters and normalization assets. Torch CPU smoke job 28673769 returned finite 15 × 9 outputs with a stationary base for samples 0, 5 and 10. Mean absolute errors across six calibrated channels and 15 timesteps were 0.56, 0.55 and 0.87 respectively. These are training examples. Only physical trials establish autonomous success.

## RTX 5070 laptop

From the Beelink project root, copy only the inference bundle to your laptop account.

```bash
scp -r deployment LAPTOP:~/stacking-deployment
```

On the laptop, use the existing working CUDA OpenPI environment. Set OPENPI to its checkout. The installer checks the exact HPC revision and refuses a conflicting adapter. If the checkout differs, create a separate worktree at the commit in openpi/install.py and set up the same CUDA dependencies there. Authenticate locally with a Hugging Face account authorized for the private model.

```bash
export OPENPI="$HOME/openpi"
export DEPLOY="$HOME/stacking-deployment"
cd "$OPENPI"
.venv/bin/python "$DEPLOY/openpi/install.py" "$OPENPI" --repo-id myg2007/stacking_merged_30eps
.venv/bin/python "$DEPLOY/serve.py"
```

The server checks the full download before loading. Confirm JAX lists the RTX GPU. The service binds to loopback. On the Beelink in a separate terminal, forward it over the laptop SSH connection. Substitute the actual SSH destination for LAPTOP.

```bash
ssh -N -o ExitOnForwardFailure=yes -L 127.0.0.1:8000:127.0.0.1:8000 LAPTOP
```

## Beelink

From the project root, activate the local LeRobot 0.3.3 environment. The client dependencies and recorded samples are staged in the user's private cache. Run the offline path first.

```bash
conda activate lerobot_v33
export PYTHONPATH="$PWD:$HOME/.cache/cleaner-baseline/client"
python deployment/control.py
```

The replay uses four frames each from episodes 0, 14 and 29. Check the printed task, camera identity, absolute follower coordinates, and per-joint errors. Inspect first targets against the recorded leader actions. Record warm median, p95 and worst round trip on the actual network. Require margin below 250 ms including observation acquisition. Each 15-step chunk executes at a nominal 30 Hz. Synchronous inference introduces a hold between chunks. Measure actual intervals from the logs.

## Supervised hardware checks

Use the original setup and matched calibration. Stop the local teleoperation host before opening the serial port. Secure the base, verify both camera views, clear the arm's reach, test the independent physical power cutoff and assign a supervisor. Check the gripper and joint ranges by teleoperation first. Confirm the physical objects match the recorded images. The recorded task wording comes directly from the dataset's task table.

Preview connects and powers the hardware, sets wheel speeds to zero and reads both cameras. It skips policy writes. On exit the software requests a hold at the measured pose with torque enabled. Any key in the focused terminal requests a software stop. Hardware faults or blocking I/O can delay it. Use the independent cutoff in an emergency and support the arm before removing power.

```bash
python deployment/control.py --mode preview --log preview.jsonl
```

Inspect fresh targets, calibration and timing. Verify the stop path. Only under direct supervision, use step for one limited target and trial for up to 30 seconds. Each asks for its mode at the terminal. Start each in the original pose and use a fresh log filename.

```bash
python deployment/control.py --mode step --log step.jsonl
python deployment/control.py --mode trial --log trial01.jsonl
```

The experimental limits allow up to 2 calibrated units per command and 5 from measured position. Review these limits against physical clearance before enabling motion. Reject a target more than 15 units from measurement, any wheel prediction, nonfinite action, invalid measurement, or missed deadline. Inspect log differences between predicted and limited targets for clipping. Keep the physical stop accessible throughout.

## Evaluation

Use the same robot, calibration, cameras, lighting, objects and start pose for all trials. Mark four reachable placements from the demonstration area (A–D) and one safe shifted placement (E). Record measured object centers in cm in a fixed table frame and photograph the setup. Freeze these marks and the order for future policies. Treat a trial as a success when the robot grasps, places and releases the object unaided and the stack stands for three seconds within 30 seconds. Count operator interventions as failures. Record infrastructure aborts separately and repeat those placements after fixing the fault. Keep all logs. Report successes / 20, per-placement counts, grasp, placement, jerk, stop and position-related errors. Compare E with A–D separately.

For the next 120 demonstrations, reserve 40 for balanced spatial coverage. Allocate the other 80 across recurring reproducible manipulation failures proportionally to their trial counts, varying one factor at a time. Resolve camera, calibration, timing or actuator faults before collecting related data. If no failure pattern emerges, balance all 120 across the workspace. Keep this checkpoint pinned, train a new revision, and repeat the same protocol.
