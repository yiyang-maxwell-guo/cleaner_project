"""Run after lekiwi_host_local.py in a second terminal."""
import time
from contextlib import ExitStack

from lerobot.robots.lekiwi import LeKiwiClient
from lerobot.teleoperators.keyboard.teleop_keyboard import KeyboardTeleop, KeyboardTeleopConfig
from lerobot.teleoperators.so100_leader import SO100Leader
from lerobot.utils.robot_utils import busy_wait
from lerobot.utils.visualization_utils import _init_rerun, log_rerun_data

from settings import FPS, client_config, leader_config


def main():
    robot = LeKiwiClient(client_config())
    leader = SO100Leader(leader_config())
    keyboard = KeyboardTeleop(KeyboardTeleopConfig(id="my_laptop_keyboard"))

    with ExitStack() as stack:
        for device in (robot, keyboard, leader):
            device.connect()
            stack.callback(device.disconnect)

        _init_rerun(session_name="lekiwi_teleop")
        while True:
            start = time.perf_counter()
            observation = robot.get_observation()
            arm = {f"arm_{key}": value for key, value in leader.get_action().items()}
            keys = keyboard.get_action()
            if robot.teleop_keys["quit"] in keys:
                break
            base = robot._from_keyboard_to_base_action(keys)
            action = {**arm, **base}
            robot.send_action(action)
            log_rerun_data(observation, action)
            busy_wait(max(1 / FPS - (time.perf_counter() - start), 0.0))


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
