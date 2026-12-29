# Cleaner LeKiwi teleoperation

Run from the cleaner_project directory on the Beelink using a graphical Linux session.
Use the existing lerobot_v33 environment on this machine. For a fresh environment,
see the setup section below.

## Run

Check robot_testing/settings.py before connecting. USB device numbers can change
after plugging devices back in. The bundled calibrations belong to this pair of arms.

| Device | Port | Profile |
| --- | --- | --- |
| SO leader | /dev/ttyACM1 | cleaner_leader |
| LeKiwi follower and wheels | /dev/ttyACM0 | cleaner_lekiwi_v2 |

The front and wrist cameras use /dev/video0 and /dev/video2 at 640×480, 30 FPS.
Both processes read robot_testing/calibration relative to the scripts. To check
the profiles with both processes stopped, run these commands with the arms supported.

```bash
conda activate lerobot_v33
python robot_testing/test_motors.py /dev/ttyACM1 6
python robot_testing/test_motors.py /dev/ttyACM0 9
```

Verify all motors match before teleoperation. Align the arms and clear the workspace.
Start the host in terminal 1. It enables torque and runs for 600 seconds.

```bash
conda activate lerobot_v33
python robot_testing/lekiwi_host_local.py
```

After the host starts waiting for commands, run in terminal 2 from the same directory.

```bash
conda activate lerobot_v33
python robot_testing/teleoperate.py
```

The client uses localhost ports 5555 and 5556. Rerun displays camera images and joint data.
Use W/A/S/D for translation, Z/X for rotation and R/F for speed. Press Q to exit
the client, then Ctrl+C in the host. Restart both processes after a host timeout.

## Fresh Python 3.10 environment

```bash
conda create -n lerobot_v33 python=3.10
conda activate lerobot_v33
python -m pip install -r robot_testing/requirements.txt
```

The existing Beelink installation already includes the LeRobot 0.3.3 limiter fix.
On a fresh stock install, apply it once inside the environment. This strips the
.pos suffix for motor lookups while retaining the host's 5.0 per-command limit.

```bash
module=$(python -c 'from lerobot.robots.lekiwi import lekiwi; print(lekiwi.__file__)')
patch --forward "$module" < robot_testing/lekiwi.patch
```

Reapply the patch after reinstalling stock LeRobot. For another robot, use its
own calibration profiles and update the IDs and ports in robot_testing/settings.py.
