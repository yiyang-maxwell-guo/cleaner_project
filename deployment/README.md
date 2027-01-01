# One GPU computer with direct USB

Use [the single-PC setup](LOCAL.md) when both cameras and the follower motor board are connected to the GPU workstation.

# Task 1 stacking baseline

The private checkpoint and exact revision are pinned in serve.py. Preserve training state on Torch. The 17 SHA-256 digests cover the JAX parameters and normalization assets. Torch CPU smoke job 28673769 returned finite 15 × 9 outputs with a stationary base for samples 0, 5 and 10. Mean absolute errors across six calibrated channels and 15 timesteps were 0.56, 0.55 and 0.87 respectively. These are training examples. Only physical trials establish autonomous success.

## Evaluation

Use the same robot, calibration, cameras, lighting, objects and start pose for all trials. Mark four reachable placements from the demonstration area (A–D) and one safe shifted placement (E). Record measured object centers in cm in a fixed table frame and photograph the setup. Freeze these marks and the order for future policies. Treat a trial as a success when the robot grasps, places and releases the object unaided and the stack stands for three seconds within 30 seconds. Count operator interventions as failures. Record infrastructure aborts separately and repeat those placements after fixing the fault. Keep all logs. Report successes / 20, per-placement counts, grasp, placement, jerk, stop and position-related errors. Compare E with A–D separately.

For the next 120 demonstrations, reserve 40 for balanced spatial coverage. Allocate the other 80 across recurring reproducible manipulation failures proportionally to their trial counts, varying one factor at a time. Resolve camera, calibration, timing or actuator faults before collecting related data. If no failure pattern emerges, balance all 120 across the workspace. Keep this checkpoint pinned, train a new revision, and repeat the same protocol.
