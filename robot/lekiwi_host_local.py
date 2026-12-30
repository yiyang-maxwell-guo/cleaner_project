#!/usr/bin/env python

# Adapted from Hugging Face LeRobot's LeKiwi host.
# Licensed under the Apache License, Version 2.0.

import base64
import json
import logging
import time
from collections import deque
from threading import Event, Thread

import cv2
import zmq

from lerobot.robots.lekiwi.config_lekiwi import LeKiwiHostConfig
from lerobot.robots.lekiwi.lekiwi import LeKiwi

from settings import follower_config


class LeKiwiHost:
    def __init__(self, config):
        self.zmq_context = zmq.Context()

        # Receive robot commands
        self.zmq_cmd_socket = self.zmq_context.socket(zmq.PULL)
        self.zmq_cmd_socket.setsockopt(zmq.CONFLATE, 1)
        self.zmq_cmd_socket.bind(
            f"tcp://127.0.0.1:{config.port_zmq_cmd}"
        )

        # Send robot observations
        self.zmq_observation_socket = self.zmq_context.socket(zmq.PUSH)
        self.zmq_observation_socket.setsockopt(zmq.CONFLATE, 1)
        self.zmq_observation_socket.bind(
            f"tcp://127.0.0.1:{config.port_zmq_observations}"
        )

        self.connection_time_s = config.connection_time_s
        self.watchdog_timeout_ms = config.watchdog_timeout_ms
        self.max_loop_freq_hz = config.max_loop_freq_hz

    def disconnect(self):
        self.zmq_observation_socket.close(linger=0)
        self.zmq_cmd_socket.close(linger=0)
        self.zmq_context.term()


def capture_frames(cameras, latest, stop, fps):
    """Publish only complete camera pairs. Never block the motor loop on a frame."""
    while not stop.is_set():
        start = time.monotonic()
        try:
            frames = {}
            for name, camera in cameras.items():
                frame = camera.async_read()
                success, buffer = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 90])
                if not success:
                    raise RuntimeError(f"JPEG encoding failed for {name}")
                frames[name] = base64.b64encode(buffer).decode("ascii")
            latest.append(frames)
        except Exception:
            logging.exception("Camera acquisition failed")
            stop.wait(0.2)
        stop.wait(max(0, 1 / fps - (time.monotonic() - start)))


def read_motor_state(robot):
    # LeRobot 0.3.3 get_observation() also waits for cameras. Read just its motor fields.
    positions = robot.bus.sync_read("Present_Position", robot.arm_motors)
    velocities = robot.bus.sync_read("Present_Velocity", robot.base_motors)
    base = robot._wheel_raw_to_body(
        velocities["base_left_wheel"],
        velocities["base_back_wheel"],
        velocities["base_right_wheel"],
    )
    return {**{f"{name}.pos": value for name, value in positions.items()}, **base}


def main():
    logging.info("Configuring LeKiwi")

    robot = LeKiwi(follower_config())

    logging.info("Connecting LeKiwi")
    robot.connect()

    host = None
    stop = Event()
    camera_worker = None

    try:
        host_config = LeKiwiHostConfig(
            connection_time_s=600,
            watchdog_timeout_ms=500,
            max_loop_freq_hz=30,
        )

        host = LeKiwiHost(host_config)

        robot.stop_base()

        latest = deque(maxlen=1)
        if robot.cameras:
            camera_worker = Thread(
                target=capture_frames,
                args=(robot.cameras, latest, stop, host.max_loop_freq_hz),
                daemon=True,
            )
            camera_worker.start()

        next_observation = time.monotonic()
        last_cmd_time = time.monotonic()
        watchdog_active = False

        start_time = time.monotonic()

        logging.info("Host ready. Waiting for commands.")

        while time.monotonic() - start_time < host.connection_time_s:
            # Wake immediately for a command, or check for a new camera pair every 2 ms.
            host.zmq_cmd_socket.poll(timeout=2, flags=zmq.POLLIN)

            # Receive and execute commands
            try:
                msg = host.zmq_cmd_socket.recv_string(zmq.NOBLOCK)
                action = dict(json.loads(msg))

                robot.send_action(action)

                last_cmd_time = time.monotonic()
                watchdog_active = False

            except zmq.Again:
                pass

            except Exception:
                logging.exception("Action execution failed")

            # Stop the base if client communication is interrupted
            if (
                time.monotonic() - last_cmd_time
                > host.watchdog_timeout_ms / 1000
                and not watchdog_active
            ):
                logging.warning("Communication timeout. Stopping base.")

                robot.stop_base()
                watchdog_active = True

            now = time.monotonic()
            if robot.cameras:
                if not latest:
                    continue
                frames = latest.pop()
            else:
                if now < next_observation:
                    continue
                next_observation = now + 1 / host.max_loop_freq_hz
                frames = {}

            observation = read_motor_state(robot)
            observation.update(frames)

            # Send observations to the client
            try:
                host.zmq_observation_socket.send_string(
                    json.dumps(observation),
                    flags=zmq.NOBLOCK,
                )

            except zmq.Again:
                pass

        logging.info("Host session finished.")

    except KeyboardInterrupt:
        logging.info("Keyboard interrupt received.")

    finally:
        logging.info("Shutting down LeKiwi")
        stop.set()

        try:
            robot.stop_base()

        except Exception:
            logging.exception("Failed to stop base.")

        try:
            if camera_worker is not None and camera_worker.ident is not None:
                camera_worker.join(timeout=1)
            robot.disconnect()

        finally:
            if host is not None:
                host.disconnect()

        logging.info("Host disconnected.")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
