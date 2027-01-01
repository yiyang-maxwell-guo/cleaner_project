# LeKiwi stacking on one Linux GPU workstation

Connect the follower controller, front camera and wrist camera directly to this computer by USB. The GPU policy and LeRobot run as separate local processes. They exchange images, calibrated positions and 15-step predictions at 127.0.0.1:8000. Both run on the same machine. Leave the Beelink, leader arm and laptop disconnected during policy operation. No SSH forwarding, Wi-Fi inference, ROS, remote robot host or background teleoperation service is required.

## Bring to the room

Use the private transfer ZIP. It includes 12 samples from training episodes 0, 14 and 29 and the calibration for the original follower. Keep the recordings private. Unzip into your Linux home directory and open a terminal in the extracted project folder containing both robot/ and deployment/. The samples are outside Git. With a fresh Git clone, also copy the Beelink's ~/.cache/cleaner-baseline/stacking-replay.npz into deployment/.

| Included files | Purpose |
| --- | --- |
| deployment/setup-local.sh, local.sh, preflight.py | Install, run, check calibration files, devices and camera views |
| deployment/serve.py, baseline.sha256.json | Pinned private model and verification of all 17 files |
| deployment/openpi/install.py, lekiwi_policy.py | Custom configuration, two-camera observation and stationary-base output adapter |
| deployment/control.py, stacking-replay.npz | Replay, supervised preview, one step, timed trial and logs |
| robot/settings.py, camera_settings.py, calibration/robots/lekiwi/*.json | Original follower calibration and 640 × 480 RGB views |
| robot/requirements.txt, robot/lekiwi.patch, deployment/wrist.patch | LeRobot 0.3.3, position limiter fix and wrist calibration fix |
| deployment/trials.csv and README.md | Baseline scoring and failure categories |

## Inference identity

* OpenPI checkout: `215abfb217dbac7d5f1273282331b9b1866c0479`
* Policy configuration: `pi05_lekiwi_stacking_lora`
* Hugging Face model: `myg2007/pi05-lekiwi-stacking-30eps-4999`
* Model revision: `8faf621525f680d50cdca9f2fe984dfe44fe89b1`

## Install once, with internet

Use native Ubuntu x86-64, a CUDA-capable NVIDIA GPU and a working driver. Check nvidia-smi. Reserve about 50 GB of free disk as a planning allowance for the Python environments, model, downloads and logs. Mount the robot as it was during recording. The hardware setup can wait until after replay.

Install system prerequisites and uv if missing. The setup script uses uv to manage the two different Python environments. OpenPI uses Python 3.11, the exact training commit from openpi/install.py and its frozen dependency lock. The controller uses Python 3.10, LeRobot 0.3.3 and the OpenPI message codec. Both patches apply only inside the new controller environment.

```bash
sudo apt update
sudo apt install git git-lfs patch build-essential libgl1 libglib2.0-0 v4l-utils pipx
pipx install uv
export PATH="$HOME/.local/bin:$PATH"
bash deployment/setup-local.sh
bash deployment/local.sh login
bash deployment/local.sh server
```

Enter a Hugging Face read token authorized for the private model when prompted. Decline Git credential storage if asked. The server fetches the pinned 6.34 GB checkpoint and normalization assets. OpenPI also fetches the PaliGemma tokenizer during initial loading. The dataset, optimizer state and training code from Torch do not need to be downloaded separately. Leave the server running. If a gated dependency or network error appears, resolve it before disconnecting internet.

## Test without any motors

In a second terminal from the same extracted directory, run:

```bash
curl -fsS http://127.0.0.1:8000/healthz
bash deployment/local.sh replay
```

Wait for the first compilation. Confirm the recorded instruction and ordering. Inspect first targets, per-joint error, and warm median, p95 and worst round-trip delay. The client rejects nonfinite actions, nonstationary base predictions and warm replay above 250 ms. Leave time for the cameras within the live 250 ms deadline. The 15 actions run at nominal 30 Hz, with synchronous inference between chunks. Check the log for actual timing. Replay measures fitting and latency on recorded data. Physical task success requires trials.

Before relying on offline operation, stop the server with Ctrl+C, disconnect networking, run `bash deployment/local.sh offline` and repeat replay. Keep the installation and model caches on this PC. For future sessions, run offline in terminal 1 and replay in terminal 2 to warm up the policy.

## USB mapping and camera inspection

Use the original robot and calibration. Identify the follower by the serial adapter ID, especially if another motor board is available. The controller needs read/write permission for the serial port and both camera devices. Check groups with `id`. On an Ubuntu workstation where allowed, add your account to dialout and video with `sudo usermod -aG dialout,video "$USER"`, then log out and back in. Close other programs that use the devices.

```bash
ls -l /dev/serial/by-id/
v4l2-ctl --list-devices
ls -l /dev/v4l/by-path/
```

In terminal 2, set these for the actual devices. The values below are examples. If the cameras are identical use distinct capture nodes, usually video-index0 on two different USB paths. You can use stable /dev/serial/by-id and /dev/v4l/by-path paths.

```bash
export LEKIWI_PORT=/dev/ttyACM0
export LEKIWI_FRONT=/dev/video0
export LEKIWI_WRIST=/dev/video2
bash deployment/local.sh cameras
```

Open camera-check/ and compare the front and wrist images with their recorded counterparts. This command only connects the cameras. Swap assignments or reposition the cameras to match the demonstration angles, colors and framing. Repeat after any wiring change. Restore the original table, start pose, lighting, yellow cube and blue cylinder. Keep wheels stationary. The original calibration belongs to this specific follower. Do not recalibrate over it to bypass a mismatch.

## Supervised progression

Stop after replay until an operator is present. Secure the base, clear the arm's reach, verify the independent power cutoff and support the arm during power changes. Start from a supported rest pose. LeRobot configuration can release and re-enable torque even during preview. Test the stop path before proceeding. Press any key in the focused control terminal to request a software stop. A stalled device or process can delay this. Keep the physical cutoff within reach.

Run each command separately from terminal 2 with the environment variables above. Each asks for confirmation. Inspect its output and log before continuing. Use a fresh filename each time.

```bash
bash deployment/local.sh preview preview01.jsonl
```

Preview skips policy motor targets. It connects the hardware, stops the base and requests a position hold on exit. Check measured and predicted positions, calibration, stability, clipping and timing.

```bash
bash deployment/local.sh step step01.jsonl
```

Step sends one limited target. Inspect direction and magnitude. The software limits changes to 2 calibrated units from the previous command and 5 from the measured position. It rejects targets over 15 units away. Verify clearance and actual stopping behavior before running longer.

```bash
bash deployment/local.sh trial trial01.jsonl
```

Trial runs for up to 30 seconds. The software requests zero base commands throughout and holds the arm with torque on at shutdown. Support the arm when powering down. Stop after any camera, calibration, tracking or deadline fault and investigate before retrying. Record each result in trials.csv following the evaluation section of README.md.
