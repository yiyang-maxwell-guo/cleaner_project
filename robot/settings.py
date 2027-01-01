"""Hardware configuration shared by both local LeKiwi processes."""
import os
from pathlib import Path

if __package__:
    from .camera_settings import FPS, get_camera_configs
else:
    from camera_settings import FPS, get_camera_configs

from lerobot.robots.lekiwi import LeKiwiClientConfig
from lerobot.robots.lekiwi.config_lekiwi import LeKiwiConfig
from lerobot.teleoperators.so100_leader import SO100LeaderConfig

CALIBRATION_DIR = Path(__file__).resolve().parent / "calibration"
LEADER_ID = "cleaner_leader"
FOLLOWER_ID = "cleaner_lekiwi_v2"
LEADER_PORT = "/dev/ttyACM1"
FOLLOWER_PORT = "/dev/ttyACM0"


def leader_config():
    return SO100LeaderConfig(
        port=LEADER_PORT,
        id=LEADER_ID,
        calibration_dir=CALIBRATION_DIR / "teleoperators/so100_leader",
    )


def follower_config():
    return LeKiwiConfig(
        port=os.getenv("LEKIWI_PORT", FOLLOWER_PORT),
        id=FOLLOWER_ID,
        calibration_dir=CALIBRATION_DIR / "robots/lekiwi",
        max_relative_target=5.0,
        cameras=get_camera_configs(),
    )


def client_config():
    return LeKiwiClientConfig(
        remote_ip="127.0.0.1",
        id=FOLLOWER_ID,
        calibration_dir=CALIBRATION_DIR / "robots/lekiwi",
        cameras=get_camera_configs(),
    )
