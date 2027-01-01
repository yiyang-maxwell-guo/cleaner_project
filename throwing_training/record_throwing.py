import argparse
import json
import shutil
from contextlib import ExitStack
from copy import deepcopy
from tempfile import TemporaryDirectory
import sys
import multiprocessing as mp
from queue import Empty, Full
from functools import partial
from pathlib import Path
from time import perf_counter
from unittest.mock import patch
from datetime import datetime

from lerobot.datasets.lerobot_dataset import LeRobotDataset, encode_video_frames
from lerobot.datasets.compute_stats import aggregate_stats
from lerobot.datasets.utils import EPISODES_PATH, EPISODES_STATS_PATH, TASKS_PATH, hw_to_dataset_features, write_info
from lerobot.record import record_loop

from lerobot.robots.lekiwi.lekiwi_client import LeKiwiClient

from lerobot.teleoperators.keyboard import (
    KeyboardTeleop,
    KeyboardTeleopConfig,
)

from lerobot.teleoperators.so100_leader import SO100Leader

# Support direct execution from inside throwing_training as well as python -m.
if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from robot.settings import FPS, client_config, leader_config


# ==========================================================
# RECORDING PARAMETERS
# ==========================================================

EPISODE_TIME_SEC = 30

TASK_DESCRIPTION = "Pick up all tall trash objects and place them in the garbage bin on the right, preserving other objects."


def run_preview(frames, statuses, stop):
    """Keep Tk and image resizing off the motor command path."""
    import tkinter as tk
    from PIL import Image, ImageTk

    window = tk.Tk()
    window.title("Throwing demonstrations")
    window.protocol("WM_DELETE_WINDOW", stop.set)
    status = tk.Label(window, font=("Sans", 14, "bold"), pady=8)
    status.grid(row=0, column=0, columnspan=2)
    views = {}
    for column, name in enumerate(("front", "wrist")):
        tk.Label(window, text=name.title()).grid(row=1, column=column)
        view = tk.Label(window, bg="black", fg="white", text="Waiting for camera…")
        view.grid(row=2, column=column)
        views[name] = view

    def refresh():
        if stop.is_set():
            window.destroy()
            return
        try:
            while True:
                status.configure(text=statuses.get_nowait())
        except Empty:
            pass
        try:
            pair = frames.get_nowait()
        except Empty:
            pair = {}
        for name, frame in pair.items():
            if frame is not None:
                image = Image.fromarray(frame)
                image.thumbnail((480, 360), Image.Resampling.BILINEAR)
                view = views[name]
                view.image = ImageTk.PhotoImage(image, master=window)
                view.configure(image=view.image)
        window.after(30, refresh)

    refresh()
    window.mainloop()


class PreviewClient(LeKiwiClient):
    preview = None

    def open_preview(self):
        context = mp.get_context("spawn")
        self.frames = context.Queue(maxsize=1)
        self.statuses = context.Queue()
        self.stop_preview = context.Event()
        self.next_preview = 0.0
        self.preview = context.Process(
            target=run_preview, args=(self.frames, self.statuses, self.stop_preview), daemon=True
        )
        self.preview.start()

    def show_status(self, text):
        if self.preview is not None and self.preview.is_alive():
            self.statuses.put_nowait(text)

    def get_observation(self):
        observation = super().get_observation()
        now = perf_counter()
        if self.preview is not None and now >= self.next_preview and self.preview.is_alive():
            self.next_preview = now + 1 / 15
            try:
                self.frames.put_nowait({key: observation.get(key) for key in ("front", "wrist")})
            except Full:
                # Skip only this preview update if the viewer is still busy.
                pass
        return observation

    def close_preview(self):
        if self.preview is None:
            return
        self.stop_preview.set()
        self.preview.join(timeout=1)
        if self.preview.is_alive():
            self.preview.terminate()
            self.preview.join()
        for queue in (self.frames, self.statuses):
            queue.cancel_join_thread()
            queue.close()
        self.preview = None


def discard_episode(dataset):
    # LeRobot 0.3.3 deletes frame directories before its queued writes finish.
    if dataset.image_writer is not None:
        dataset.image_writer.wait_until_done()
    dataset.clear_episode_buffer()


def undo_last_episode(dataset):
    """Remove the last committed episode from this session's LeRobot v2.1 dataset."""
    meta = dataset.meta
    if not meta.total_episodes:
        return
    if dataset.episode_buffer["size"]:
        raise RuntimeError("Cannot undo while recording an episode.")

    index = meta.total_episodes - 1
    files = [dataset.root / meta.get_data_file_path(index)]
    files.extend(dataset.root / meta.get_video_file_path(index, key) for key in meta.video_keys)
    if any(not path.is_file() for path in files):
        raise FileNotFoundError("Missing episode data or video. Undo cancelled.")

    # Prepare the replacement metadata before moving any saved files.
    updated = deepcopy(meta)
    length = updated.episodes.pop(index)["length"]
    updated.episodes_stats.pop(index)
    updated.stats = aggregate_stats(list(updated.episodes_stats.values())) if index else {}
    updated.info.update(
        total_episodes=index,
        total_frames=meta.total_frames - length,
        total_videos=index * len(meta.video_keys),
        total_chunks=meta.get_episode_chunk(index - 1) + 1 if index else 0,
        splits={"train": f"0:{index}"},
    )
    if not index:
        updated.tasks.clear()
        updated.task_to_task_index.clear()
        updated.info["total_tasks"] = 0

    # Stage outside the dataset so LeRobot's recursive file counts stay correct.
    with TemporaryDirectory(dir=dataset.root.parent) as tmp:
        staging = Path(tmp)
        shutil.copytree(dataset.root / "meta", staging / "meta")
        for relative in (EPISODES_PATH, EPISODES_STATS_PATH):
            path = staging / relative
            lines = path.read_bytes().splitlines(keepends=True)
            if len(lines) != index + 1 or json.loads(lines[-1])["episode_index"] != index:
                raise ValueError(f"Unexpected episode order in {relative}. Undo cancelled.")
            path.write_bytes(b"".join(lines[:-1]))
        if not index:
            (staging / TASKS_PATH).write_text("")
        write_info(updated.info, staging)
        remaining = dataset.hf_dataset.select(range(updated.total_frames))

        with ExitStack() as rollback:
            for path in [*files, dataset.root / "meta"]:
                backup = staging / "original" / path.relative_to(dataset.root)
                backup.parent.mkdir(parents=True, exist_ok=True)
                path.rename(backup)
                rollback.callback(backup.rename, path)
            (staging / "meta").rename(dataset.root / "meta")
            rollback.pop_all()

    dataset.meta = updated
    dataset.hf_dataset = remaining
    dataset.episode_buffer = dataset.create_episode_buffer()


def save_episode(dataset, fast_save):
    start = perf_counter()
    if fast_save:
        # LeRobot 0.3.3 hardcodes the encoder inside the dataset module.
        encoder = partial(encode_video_frames, vcodec="h264", crf=18)
        with patch("lerobot.datasets.lerobot_dataset.encode_video_frames", encoder):
            dataset.save_episode()
    else:
        dataset.save_episode()
    print(f"Episode saved in {perf_counter() - start:.1f} seconds.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--fast-save", action="store_true", help="Encode videos with H.264 for faster saves and larger files."
    )
    args = parser.parse_args()


    # ======================================================
    # ROBOT AND TELEOPERATOR CONFIGURATIONS
    # ======================================================

    keyboard_config = KeyboardTeleopConfig()

    robot = PreviewClient(client_config())
    leader_arm = SO100Leader(leader_config())
    keyboard = KeyboardTeleop(keyboard_config)

    # ======================================================
    # DATASET FEATURES
    # ======================================================

    action_features = hw_to_dataset_features(
        robot.action_features,
        "action",
    )

    observation_features = hw_to_dataset_features(
        robot.observation_features,
        "observation",
    )

    dataset_features = {
        **action_features,
        **observation_features,
    }

    # ======================================================
    # CREATE LOCAL DATASET
    # ======================================================

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    dataset_root = (
        Path.home()
        / "cleaner_datasets"
        / "throwing_demos"
        / f"throwing_demo_{timestamp}"
    )

    dataset_root.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    dataset = LeRobotDataset.create(
        repo_id="local/throwing_demo",
        root=dataset_root,
        fps=FPS,
        features=dataset_features,
        robot_type=robot.name,
        use_videos=True,
        image_writer_threads=4,
    )

    print("\nDataset features:")
    print(dataset_features)

    print("\nDataset location:")
    print(dataset_root)

    listener = None
    recorded_episodes = 0

    try:

        # ==================================================
        # CONNECT DEVICES
        # ==================================================

        print("\nConnecting to LeKiwi...")
        robot.connect()

        print("Connecting leader arm...")
        leader_arm.connect()

        print("Connecting keyboard...")
        keyboard.connect()

        if not (
            robot.is_connected
            and leader_arm.is_connected
            and keyboard.is_connected
        ):
            raise RuntimeError(
                "Robot, leader arm or keyboard is not connected."
            )

        from pynput.keyboard import Key, Listener

        events = {"exit_early": False, "stop_recording": False, "rerecord_episode": False}
        phase = None
        held = set()
        undo_pending = False
        undo_requested = False

        def on_press(key):
            nonlocal undo_pending, undo_requested
            if key not in (Key.enter, Key.left, Key.right, Key.esc, Key.backspace, Key.delete) or key in held:
                return
            held.add(key)
            if key == Key.esc:
                events["stop_recording"] = True
                events["exit_early"] = True
            elif events["exit_early"]:
                return
            elif phase == "ready" and key == Key.backspace:
                if not recorded_episodes:
                    print("No saved episode to delete.", flush=True)
                    return
                undo_pending = True
                prompt = f"Delete episode {recorded_episodes}? Delete to confirm, Enter to cancel."
                print(prompt, flush=True)
                robot.show_status(prompt)
            elif phase == "ready" and undo_pending:
                if key == Key.delete:
                    undo_requested = True
                    events["exit_early"] = True
                elif key == Key.enter:
                    undo_pending = False
                    robot.show_status(f"Episode {episode}  •  Enter: Record   Backspace: Undo last save")
                    print("Deletion cancelled. Press Enter to record.", flush=True)
            elif phase == "ready" and key == Key.enter:
                events["exit_early"] = True
            elif phase == "recording" and key in (Key.right, Key.left):
                events["rerecord_episode"] = key == Key.left
                events["exit_early"] = True

        def on_release(key):
            held.discard(key)

        listener = Listener(on_press=on_press, on_release=on_release)
        listener.start()

        robot.open_preview()
        print("\nAll devices connected.")
        print("Enter: Start recording | Right: Save | Left: Retry | Backspace: Undo last save | Esc: Stop")

        while not events["stop_recording"]:
            episode = recorded_episodes + 1
            robot.show_status(f"Episode {episode}  •  Enter: Record   Backspace: Undo last save")
            phase = "ready"
            print(
                f"\nEpisode {episode}: Teleoperation active. "
                "Press ENTER to start recording.",
                flush=True,
            )
            # Without a dataset, LeRobot forwards actions without saving frames.
            record_loop(
                robot=robot,
                events=events,
                fps=FPS,
                teleop=[leader_arm, keyboard],
                control_time_s=float("inf"),
                single_task=TASK_DESCRIPTION,
                display_data=False,
            )
            phase = None
            if events["stop_recording"]:
                break
            if undo_requested:
                undo_requested = undo_pending = False
                events["exit_early"] = False
                undo_last_episode(dataset)
                recorded_episodes = dataset.meta.total_episodes
                print(f"Deleted episode {episode - 1}. Total saved: {recorded_episodes}", flush=True)
                continue

            robot.show_status(f"Recording episode {episode}  •  → Save   ← Retry   Esc Stop")
            phase = "recording"
            print(f"\nRecording episode {episode}", flush=True)
            record_loop(
                robot=robot,
                events=events,
                fps=FPS,
                dataset=dataset,
                teleop=[leader_arm, keyboard],
                control_time_s=EPISODE_TIME_SEC,
                single_task=TASK_DESCRIPTION,
                display_data=False,
            )
            phase = None

            # Do not save an interrupted demonstration
            if events["stop_recording"]:
                discard_episode(dataset)
                break

            if events["rerecord_episode"]:
                print("Discarding episode.")

                events["rerecord_episode"] = False
                events["exit_early"] = False

                discard_episode(dataset)

                continue

            # ==============================================
            # SAVE COMPLETED EPISODE
            # ==============================================

            robot.show_status(f"Saving episode {episode}…")
            print("Saving episode...")

            events["exit_early"] = False
            save_episode(dataset, args.fast_save)

            recorded_episodes += 1

            print(f"Saved episode {episode}. Total saved: {recorded_episodes}", flush=True)

    except KeyboardInterrupt:
        print("\nRecording interrupted by user.")

    finally:

        # ==================================================
        # DISCONNECT DEVICES
        # ==================================================

        robot.close_preview()

        if robot.is_connected:
            robot.disconnect()

        if leader_arm.is_connected:
            leader_arm.disconnect()

        if keyboard.is_connected:
            keyboard.disconnect()

        if listener is not None:
            listener.stop()

        stop_writer = getattr(dataset, "stop_image_writer", None)

        if callable(stop_writer):
            stop_writer()

        # Count only saved episodes, including when the session ends early.
        final_root = dataset_root.with_name(f"{dataset_root.name}_{recorded_episodes}eps")
        if final_root.exists():
            print(f"Destination already exists: {final_root}. Keeping the original folder.")
        else:
            dataset_root = dataset_root.rename(final_root)

        print("\nRecording session ended.")
        print("Episodes saved:", recorded_episodes)
        print("Dataset location:", dataset_root)


if __name__ == "__main__":
    main()
