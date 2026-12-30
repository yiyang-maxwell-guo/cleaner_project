from lerobot.cameras.opencv.configuration_opencv import OpenCVCameraConfig


FPS = 30


def get_camera_configs():
    return {
        "front": OpenCVCameraConfig(
            index_or_path="/dev/video0",
            fps=FPS,
            width=640,
            height=480,
        ),
        "wrist": OpenCVCameraConfig(
            index_or_path="/dev/video2",
            fps=FPS,
            width=640,
            height=480,
        ),
    }
