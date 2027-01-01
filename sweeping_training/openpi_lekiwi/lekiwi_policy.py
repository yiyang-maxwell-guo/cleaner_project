"""Single-arm LeKiwi sweeping. All joint coordinates use LeRobot's calibrated units."""

import dataclasses

import numpy as np

from openpi import transforms

ARM_DIM = 6
ROBOT_DIM = 9


def camera_rgb(frame):
    """LeRobot supplies CHW floats in [0, 1]. Deployment can supply HWC RGB bytes."""
    image = np.asarray(frame)
    if image.ndim != 3:
        raise ValueError(f"Expected one RGB image, got {image.shape}")
    if image.shape[0] == 3 and image.shape[-1] != 3:
        image = np.moveaxis(image, 0, -1)
    if image.shape[-1] != 3:
        raise ValueError(f"Expected three image channels, got {image.shape}")
    if np.issubdtype(image.dtype, np.floating):
        if not np.isfinite(image).all() or image.min() < 0 or image.max() > 1:
            raise ValueError("Floating-point RGB images must be in [0, 1]")
        image = np.rint(image * 255).astype(np.uint8)
    if image.dtype != np.uint8:
        raise ValueError(f"Expected RGB bytes or normalized floats, got {image.dtype}")
    return np.ascontiguousarray(image)


@dataclasses.dataclass(frozen=True)
class LeKiwiInputs(transforms.DataTransformFn):
    """Use follower proprioception and absolute leader targets in the same joint order."""

    def __call__(self, data: dict) -> dict:
        front = camera_rgb(data["front"])
        wrist = camera_rgb(data["wrist"])
        state = np.asarray(data["state"], dtype=np.float32)
        if state.shape != (ROBOT_DIM,) or not np.isfinite(state).all():
            raise ValueError("Expected nine finite LeKiwi state values")
        result = {
            "state": state[:ARM_DIM].copy(),
            "image": {
                "base_0_rgb": front,
                "left_wrist_0_rgb": wrist,
                "right_wrist_0_rgb": np.zeros_like(front),
            },
            "image_mask": {
                "base_0_rgb": np.True_,
                "left_wrist_0_rgb": np.True_,
                "right_wrist_0_rgb": np.False_,
            },
            "prompt": data["prompt"],
        }
        if "actions" in data:
            actions = np.asarray(data["actions"], dtype=np.float32)
            if actions.ndim != 2 or actions.shape[-1] != ROBOT_DIM or not np.isfinite(actions).all():
                raise ValueError("Expected a finite [horizon, 9] LeKiwi action chunk")
            if np.any(actions[:, ARM_DIM:] != 0):
                raise ValueError("Stationary sweeping requires zero base commands")
            result["actions"] = actions[:, :ARM_DIM].copy()
        return result


@dataclasses.dataclass(frozen=True)
class LeKiwiOutputs(transforms.DataTransformFn):
    """After unnormalization, discard model padding and force the mobile base to stop."""

    def __call__(self, data: dict) -> dict:
        predictions = np.asarray(data["actions"], dtype=np.float32)
        if predictions.ndim != 2 or predictions.shape[-1] < ARM_DIM:
            raise ValueError(f"Unexpected policy output shape: {predictions.shape}")
        arm = predictions[:, :ARM_DIM]
        if not np.isfinite(arm).all():
            raise ValueError("Non-finite predicted joint target")
        commands = np.zeros((len(arm), ROBOT_DIM), dtype=np.float32)
        commands[:, :ARM_DIM] = arm
        return {"actions": commands}


@dataclasses.dataclass(frozen=True)
class LeKiwiTransforms:
    def __call__(self, model_config) -> transforms.Group:
        return transforms.Group(inputs=[LeKiwiInputs()], outputs=[LeKiwiOutputs()])
