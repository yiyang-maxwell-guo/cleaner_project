"""Check the controller and recorded examples without connecting to any motor."""
import argparse
import os
from pathlib import Path

import cv2
import numpy as np
from lerobot.cameras.utils import make_cameras_from_configs
from lerobot.robots.lekiwi.lekiwi import LeKiwi

from control import NAMES, validate
from robot.settings import follower_config


def save_pair(folder, name, frame, reference):
    if frame.dtype != np.uint8 or frame.shape != (480, 640, 3):
        raise ValueError(f"Unexpected {name} image format")
    for label, rgb in (("live", frame), ("recorded", reference)):
        path = folder / f"{name}-{label}.png"
        if not cv2.imwrite(str(path), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)):
            raise OSError(f"Could not save {path}")
        print(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("samples", type=Path)
    parser.add_argument("--devices", action="store_true")
    parser.add_argument("--cameras", action="store_true")
    args = parser.parse_args()
    cfg = follower_config()
    robot = LeKiwi(cfg)
    if not robot.calibration or set(robot.calibration) != set(robot.bus.motors):
        raise ValueError("Missing or incomplete follower calibration")
    if tuple(robot.arm_motors) != tuple(name[:-4] for name in NAMES[:6]):
        raise ValueError("Arm motor order differs from recorded order")
    print("Calibration", robot.calibration_fpath)
    print("Follower", cfg.port)
    with np.load(args.samples, allow_pickle=False) as samples:
        if tuple(samples["names"]) != NAMES:
            raise ValueError("Recorded joint order differs from client")
        for chunk in samples["action"]:
            validate(chunk)
        print(len(samples["state"]), "examples:", str(samples["prompt"]))
        for name, camera in cfg.cameras.items():
            print(name, camera.index_or_path)
        if args.devices or args.cameras:
            required = ["LEKIWI_FRONT", "LEKIWI_WRIST"]
            if args.devices:
                required.append("LEKIWI_PORT")
            for key in required:
                path = os.environ.get(key)
                if not path or not os.access(path, os.R_OK | os.W_OK):
                    raise SystemExit(f"Set {key} to an accessible device. See deployment/LOCAL.md")
            front, wrist = (Path(os.environ[key]).resolve() for key in required[:2])
            if front == wrist:
                raise ValueError("Choose two distinct video devices")
        if args.cameras:
            folder = Path("camera-check")
            folder.mkdir(exist_ok=True)
            cameras = make_cameras_from_configs(cfg.cameras)
            try:
                for camera in cameras.values():
                    camera.connect()
                for name, camera in cameras.items():
                    save_pair(folder, name, camera.read(), samples[name][0])
            finally:
                for camera in cameras.values():
                    if camera.is_connected:
                        camera.disconnect()


if __name__ == "__main__":
    main()
