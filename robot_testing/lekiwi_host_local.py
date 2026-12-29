#!/usr/bin/env python

# Copyright 2024 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import base64
import json
import logging
import time

import cv2
import zmq

from lerobot.robots.lekiwi.config_lekiwi import LeKiwiHostConfig
from lerobot.robots.lekiwi.lekiwi import LeKiwi
from settings import follower_config

class LeKiwiHost:
    def __init__(self, config: LeKiwiHostConfig):
        self.zmq_context = zmq.Context()

        # Socket for receiving commands from the client
        self.zmq_cmd_socket = self.zmq_context.socket(zmq.PULL)
        self.zmq_cmd_socket.setsockopt(zmq.CONFLATE, 1)
        self.zmq_cmd_socket.bind(
            f"tcp://127.0.0.1:{config.port_zmq_cmd}"
        )

        # Socket for sending observations to the client
        self.zmq_observation_socket = self.zmq_context.socket(zmq.PUSH)
        self.zmq_observation_socket.setsockopt(zmq.CONFLATE, 1)
        self.zmq_observation_socket.bind(
            f"tcp://127.0.0.1:{config.port_zmq_observations}"
        )

        self.connection_time_s = config.connection_time_s
        self.watchdog_timeout_ms = config.watchdog_timeout_ms
        self.max_loop_freq_hz = config.max_loop_freq_hz

    def disconnect(self):
        self.zmq_observation_socket.close()
        self.zmq_cmd_socket.close()
        self.zmq_context.term()


def main():
    # Configure the physical LeKiwi
    logging.info("Configuring LeKiwi")
    robot = LeKiwi(follower_config())

    # Connect to the physical robot
    logging.info("Connecting LeKiwi")
    robot.connect()

    # Configure the host
    logging.info("Starting HostAgent")

    host_config = LeKiwiHostConfig(
        connection_time_s=600
    )

    host = LeKiwiHost(host_config)

    last_cmd_time = time.time()
    watchdog_active = False

    # Print diagnostic information once per second
    last_debug_time = 0.0

    logging.info("Waiting for commands...")

    try:
        start = time.perf_counter()
        duration = 0

        # Main control loop
        while duration < host.connection_time_s:
            loop_start_time = time.time()

            debug_now = False
            try:
                # Receive action from the teleoperation client
                msg = host.zmq_cmd_socket.recv_string(zmq.NOBLOCK)

                # Convert JSON message into a Python dictionary
                data = dict(json.loads(msg))

                # Determine whether to print diagnostic information
                debug_now = time.monotonic() - last_debug_time >= 1.0

                if debug_now:
                    print("Received:", data, flush=True)
                    last_debug_time = time.monotonic()

                # Send action to the physical robot
                _action_sent = robot.send_action(data)

                if debug_now:
                    print("Commanded:", _action_sent, flush=True)

                last_cmd_time = time.time()
                watchdog_active = False

            except zmq.Again:
                if not watchdog_active:
                    logging.warning("No command available")

            except Exception:
                logging.exception("Action reception or execution failed")

            # Stop the mobile base if communication is interrupted
            now = time.time()

            if (
                now - last_cmd_time > host.watchdog_timeout_ms / 1000
                and not watchdog_active
            ):
                logging.warning(
                    f"Command not received for more than "
                    f"{host.watchdog_timeout_ms} milliseconds. "
                    "Stopping the base."
                )

                watchdog_active = True
                robot.stop_base()

            # Read current robot observations
            last_observation = robot.get_observation()

            if debug_now:
                state = {k: v for k, v in last_observation.items() if k not in robot.cameras}
                print("Observed:", state, flush=True)

            # Encode camera images (skipped when cameras={})
            for cam_key, _ in robot.cameras.items():
                ret, buffer = cv2.imencode(
                    ".jpg",
                    last_observation[cam_key],
                    [int(cv2.IMWRITE_JPEG_QUALITY), 90]
                )

                if ret:
                    last_observation[cam_key] = base64.b64encode(
                        buffer
                    ).decode("utf-8")
                else:
                    last_observation[cam_key] = ""

            # Send observations back to the client
            try:
                host.zmq_observation_socket.send_string(
                    json.dumps(last_observation),
                    flags=zmq.NOBLOCK
                )

            except zmq.Again:
                logging.info("Dropping observation, no client connected")

            # Maintain the desired control frequency
            elapsed = time.time() - loop_start_time

            time.sleep(
                max(1 / host.max_loop_freq_hz - elapsed, 0)
            )

            duration = time.perf_counter() - start

        print("Cycle time reached.")

    except KeyboardInterrupt:
        print("Keyboard interrupt received. Exiting...")

    finally:
        print("Shutting down LeKiwi Host.")

        # Stop the wheels before disconnecting
        try:
            robot.stop_base()
        except Exception:
            logging.exception("Failed to stop the mobile base")

        try:
            robot.disconnect()
        finally:
            host.disconnect()

    logging.info("Finished LeKiwi cleanly")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
