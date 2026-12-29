import json
import sys

from settings import CALIBRATION_DIR

from lerobot.motors import Motor, MotorNormMode
from lerobot.motors.feetech import FeetechMotorsBus

port = sys.argv[1]
num_motors = int(sys.argv[2])

motors = {
    f"motor_{i}": Motor(
        i,
        "sts3215",
        MotorNormMode.RANGE_M100_100
    )
    for i in range(1, num_motors + 1)
}

bus = FeetechMotorsBus(
    port=port,
    motors=motors
)

bus.connect()

try:
    actual = {
        c.id: (c.homing_offset, c.range_min, c.range_max)
        for c in bus.read_calibration().values()
    }

    if num_motors == 6:
        folder = CALIBRATION_DIR / "teleoperators"
    else:
        folder = CALIBRATION_DIR / "robots/lekiwi"

    for path in folder.rglob("*.json"):
        with open(path) as f:
            data = json.load(f)

        saved = {
            c["id"]: (
                c["homing_offset"],
                c["range_min"],
                c["range_max"]
            )
            for c in data.values()
        }

        print(path)
        for i in range(1, num_motors + 1):
            result = "MATCH" if i in saved and saved[i] == actual.get(i) else "NO MATCH"
            print(f"Motor {i}:", result)
finally:
    bus.disconnect(disable_torque=False)
