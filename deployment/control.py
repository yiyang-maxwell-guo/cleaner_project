"""LeKiwi baseline. Replay by default. No robot imports on the offline path."""
import argparse
import json
from pathlib import Path
import select
import sys
import termios
import time
import tty

import numpy as np
from websockets.sync.client import connect

try:
    from openpi_client import msgpack_numpy as codec
except ImportError:
    import msgpack_numpy as codec

from serve import CONFIG, REV

CACHE = Path.home() / ".cache/cleaner-baseline"
PERIOD = 1 / 30
LOW = np.array([-100] * 5 + [0])
HIGH = np.full(6, 100)
NAMES = ("arm_shoulder_pan.pos", "arm_shoulder_lift.pos", "arm_elbow_flex.pos",
         "arm_wrist_flex.pos", "arm_wrist_roll.pos", "arm_gripper.pos",
         "x.vel", "y.vel", "theta.vel")


def validate(chunk):
    if chunk.shape != (15, 9) or not np.isfinite(chunk).all() or chunk[:, 6:].any():
        raise ValueError("Bad action shape, nonfinite target or mobile base command")
    return chunk[:, :6]


def bounded(target, current, previous):
    if not np.isfinite(current).all() or (current < LOW).any() or (current > HIGH).any():
        raise ValueError("Invalid measured joint position")
    if not np.isfinite(target).all() or not np.isfinite(previous).all():
        raise ValueError("Nonfinite arm target")
    if (target < LOW - 3).any() or (target > HIGH + 3).any() or np.max(abs(target - current)) > 15:
        raise ValueError("Target outside supervised operating bounds")
    lower = np.maximum.reduce([LOW, current - 5, previous - 2])
    upper = np.minimum.reduce([HIGH, current + 5, previous + 2])
    if (lower > upper).any():
        raise ValueError("Excessive tracking error")
    return np.clip(target, lower, upper)


def predict(ws, obs, timeout):
    for camera in ("front", "wrist"):
        frame = obs[camera]
        if frame.shape != (480, 640, 3) or frame.dtype != np.uint8:
            raise ValueError(f"Invalid {camera} RGB frame")
    if obs["state"].shape != (9,) or not np.isfinite(obs["state"]).all():
        raise ValueError("Invalid follower state")
    start = time.monotonic()
    ws.send(codec.packb(obs))
    deadline = start + timeout
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("Policy response deadline expired")
        if timeout < 1:
            check_stop()
        try:
            reply = ws.recv(timeout=min(remaining, 0.02) if timeout < 1 else remaining)
            break
        except TimeoutError:
            continue
    if not isinstance(reply, bytes):
        raise RuntimeError("Policy server returned an error")
    result = codec.unpackb(reply)
    return validate(result["actions"]), (time.monotonic() - start) * 1000


def replay(ws, data):
    delays, errors = [], []
    for i, state in enumerate(data["state"]):
        obs = {key: data[key][i] for key in ("front", "wrist")}
        obs.update(state=state, prompt=str(data["prompt"]))
        arm, ms = predict(ws, obs, 180 if i == 0 else 5)
        reference = validate(data["action"][i])
        errors.append(np.mean(abs(arm - reference), axis=0))
        delays.append(ms)
        print(i, round(ms, 1), "ms", "first target", arm[0].round(2))
    print("Warm p50/p95/max ms", np.percentile(delays[1:], [50, 95, 100]))
    print("Mean absolute error by joint", np.mean(errors, axis=0))
    if max(delays[1:]) >= 250:
        raise TimeoutError("Replay exceeds the live latency budget")


def check_stop():
    if select.select([sys.stdin], [], [], 0)[0]:
        raise InterruptedError("Operator stop")


def live(ws, prompt, mode, log):
    from robot.settings import follower_config
    from lerobot.robots.lekiwi.lekiwi import LeKiwi

    config = follower_config()
    if config.max_relative_target != 5 or config.use_degrees:
        raise ValueError("Check calibrated LeKiwi settings")
    # Keep torque on during a software stop so the arm does not drop.
    config.disable_torque_on_disconnect = False
    robot = LeKiwi(config)
    if set(robot.arm_motors) != {k[:-4] for k in NAMES[:6]}:
        raise ValueError("Unexpected motor order")
    if input(f"Clear workspace, cutoff ready. Type {mode} to connect: ") != mode:
        return
    terminal = termios.tcgetattr(sys.stdin)
    previous = None
    try:
        tty.setcbreak(sys.stdin)
        robot.connect(calibrate=False)
        robot.stop_base()
        if not robot.is_calibrated:
            raise RuntimeError("Calibration mismatch")
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline:
            check_stop()
            # Discard queued frames before requesting a fresh pair.
            for camera in robot.cameras.values():
                camera.async_read(timeout_ms=150)
            captured = time.monotonic()
            obs = robot.get_observation()
            state = np.array([obs[k] for k in NAMES], dtype=np.float32)
            if np.any(state[6:] != 0):
                raise RuntimeError("Base motion detected")
            arm, ms = predict(ws, dict(front=obs["front"], wrist=obs["wrist"],
                                       state=state, prompt=prompt), 0.25)
            if time.monotonic() - captured > 0.25:
                raise TimeoutError("Stale observation")
            if previous is None or mode == "preview":
                previous = state[:6]
            print("ms", round(ms, 1), "measured", state[:6], "first target", arm[0])
            start = time.monotonic()
            for i, target in enumerate(arm):
                due = start + i * PERIOD
                time.sleep(max(0, due - time.monotonic()))
                check_stop()
                positions = robot.bus.sync_read("Present_Position", robot.arm_motors)
                current = np.array([positions[k[:-4]] for k in NAMES[:6]])
                goal = bounded(target, current, previous)
                if time.monotonic() - due > PERIOD or time.monotonic() >= deadline:
                    raise TimeoutError("Missed control deadline")
                check_stop()
                if mode != "preview":
                    command = dict(zip(NAMES[:6], goal.tolist()))
                    command.update(dict.fromkeys(NAMES[6:], 0.0))
                    robot.send_action(command)
                    previous = goal
                    if time.monotonic() - due > PERIOD:
                        raise TimeoutError("Motor write overran 30 Hz deadline")
                print(json.dumps(dict(t=time.monotonic(), state=current.tolist(), ms=ms,
                                      predicted=target.tolist(), limited=goal.tolist())), file=log, flush=True)
                if mode == "step":
                    return
            time.sleep(max(0, start + 15 * PERIOD - time.monotonic()))
    finally:
        try:
            termios.tcsetattr(sys.stdin, termios.TCSANOW, terminal)
        finally:
            stop_robot(robot)


def stop_robot(robot):
    if robot.bus.is_connected:
        try:
            robot.stop_base()
            robot.bus.sync_write("Goal_Position", robot.bus.sync_read("Present_Position", robot.arm_motors))
        finally:
            if robot.is_connected:
                robot.disconnect()
            else:
                robot.bus.disconnect(False)
                for camera in robot.cameras.values():
                    if camera.is_connected:
                        camera.disconnect()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["replay", "preview", "step", "trial"], default="replay")
    parser.add_argument("--samples", type=Path, default=CACHE / "stacking-replay.npz")
    parser.add_argument("--log", type=Path)
    args = parser.parse_args()
    with np.load(args.samples) as data, connect("ws://127.0.0.1:8000", compression=None,
                                              max_size=1 << 20, close_timeout=0.2) as ws:
        meta = codec.unpackb(ws.recv(timeout=5))
        if meta.get("revision") != REV or meta.get("config") != CONFIG or tuple(data["names"]) != NAMES:
            raise ValueError("Policy revision, configuration or joint order mismatch")
        print(str(data["prompt"]), NAMES)
        if args.mode == "replay":
            replay(ws, data)
        else:
            if not args.log:
                parser.error("Specify a fresh --log path")
            with args.log.open("x") as log:
                print(json.dumps(dict(revision=REV, mode=args.mode, prompt=str(data["prompt"]))), file=log)
                live(ws, str(data["prompt"]), args.mode, log)


if __name__ == "__main__":
    main()
