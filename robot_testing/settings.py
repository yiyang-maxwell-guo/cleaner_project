"""Hardware configuration shared by both local LeKiwi processes."""
from pathlib import Path

from lerobot.cameras.opencv.configuration_opencv import OpenCVCameraConfig
from lerobot.robots.lekiwi import LeKiwiClientConfig
from lerobot.robots.lekiwi.config_lekiwi import LeKiwiConfig
from lerobot.teleoperators.so100_leader import SO100LeaderConfig

CALIBRATION_DIR = Path(__file__).resolve().parent / "calibration"
LEADER_ID = "cleaner_leader"
FOLLOWER_ID = "cleaner_lekiwi_v2"
LEADER_PORT = "/dev/ttyACM1"
FOLLOWER_PORT = "/dev/ttyACM0"
CAMERAS = {"front": "/dev/video0", "wrist": "/dev/video2"}
FPS = 30


def cameras():
    return {
        name: OpenCVCameraConfig(index_or_path=device, fps=FPS, width=640, height=480)
        for name, device in CAMERAS.items()
    }


def leader_config():
    return SO100LeaderConfig(
        port=LEADER_PORT,
        id=LEADER_ID,
        calibration_dir=CALIBRATION_DIR / "teleoperators/so100_leader",
    )


def follower_config():
    return LeKiwiConfig(
        port=FOLLOWER_PORT,
        id=FOLLOWER_ID,
        calibration_dir=CALIBRATION_DIR / "robots/lekiwi",
        max_relative_target=5.0,
        cameras=cameras(),
    )


def client_config():
    return LeKiwiClientConfig(
        remote_ip="127.0.0.1",
        id=FOLLOWER_ID,
        calibration_dir=CALIBRATION_DIR / "robots/lekiwi",
        cameras=cameras(),
    )
