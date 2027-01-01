"""Merge selected local LeRobot v2.1 throwing sessions in command-line order."""

import argparse
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import av
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from lerobot.datasets.lerobot_dataset import LeRobotDatasetMetadata


def replace_index(table, stats, key, values):
    """Keep Parquet types, Hugging Face schema metadata and episode statistics aligned."""
    field = table.schema.field(key)
    stats[key] = {
        "min": np.array([values.min()]),
        "max": np.array([values.max()]),
        "mean": np.array([values.mean()]),
        "std": np.array([values.std()]),
        "count": np.array([len(values)]),
    }
    return table.set_column(table.schema.get_field_index(key), field, pa.array(values, type=field.type))


def copy_episode(source, output, index):
    episode = source.episodes[index]
    length = episode["length"]
    table = pq.read_table(source.root / source.get_data_file_path(index))
    if not length or len(table) != length or not np.all(table["episode_index"].to_numpy() == index):
        raise ValueError(f"Invalid episode {index} in {source.root}")
    if not np.array_equal(table["frame_index"].to_numpy(), np.arange(length)):
        raise ValueError(f"Invalid frame order in {source.root}, episode {index}")

    new_index = output.total_episodes
    stats = source.episodes_stats[index].copy()
    table = replace_index(table, stats, "episode_index", np.full(length, new_index))
    table = replace_index(table, stats, "index", output.total_frames + np.arange(length))

    task_ids = table["task_index"].to_numpy()
    remapped = {}
    for task_id in np.unique(task_ids):
        task = source.tasks[int(task_id)]
        if output.get_task_index(task) is None:
            output.add_task(task)
        remapped[task_id] = output.get_task_index(task)
    table = replace_index(table, stats, "task_index", np.array([remapped[i] for i in task_ids]))

    dest = output.root / output.get_data_file_path(new_index)
    dest.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, dest)
    for key in source.video_keys:
        video = source.root / source.get_video_file_path(index, key)
        with av.open(str(video)) as container:
            stream = container.streams.video[0]
            if stream.frames != length or stream.average_rate != source.fps:
                raise ValueError(f"Unexpected frame count or FPS in {video}")
        dest = output.root / output.get_video_file_path(new_index, key)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(video, dest)

    output.save_episode(new_index, length, episode["tasks"], stats)


def merge_sessions(sessions, destination):
    if destination.exists():
        raise FileExistsError(f"Output already exists: {destination}")
    if len(set(sessions)) != len(sessions):
        raise ValueError("A session was specified more than once.")

    sources = []
    for path in sessions:
        if not (path / "meta/info.json").is_file():
            raise ValueError(f"Missing meta/info.json in {path}")
        source = LeRobotDatasetMetadata(f"local/{path.name}", root=path)
        if source.info["codebase_version"] != "v2.1" or not source.total_episodes:
            raise ValueError(f"Expected a nonempty LeRobot v2.1 session: {path}")
        if source.info["splits"] != {"train": f"0:{source.total_episodes}"}:
            raise ValueError(f"Expected a training-only recording: {path}")
        if sources:
            for key in ("robot_type", "fps", "features"):
                if source.info[key] != sources[0].info[key]:
                    raise ValueError(f"Incompatible {key} in {path}")
        sources.append(source)

    first = sources[0]
    with TemporaryDirectory(dir=destination.parent) as tmp:
        output = LeRobotDatasetMetadata.create(
            repo_id=f"local/{destination.name}",
            root=Path(tmp) / "merged",
            fps=first.fps,
            features=first.features,
            robot_type=first.robot_type,
        )
        for source in sources:
            print(f"Adding {source.root.name} ({source.total_episodes} episodes)", flush=True)
            for index in range(source.total_episodes):
                copy_episode(source, output, index)
        if output.total_frames != sum(source.total_frames for source in sources):
            raise ValueError("Source frame counts disagree with episode lengths.")
        output.root.rename(destination)
    print(f"Saved {output.total_episodes} episodes, {output.total_frames} frames to {destination}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sessions", nargs="+", help="Session folder names in the order to merge")
    parser.add_argument("--output", required=True, help="New dataset folder name")
    parser.add_argument("--root", type=Path, default=Path.home() / "cleaner_datasets" / "throwing_demos")
    args = parser.parse_args()
    for name in [*args.sessions, args.output]:
        if name in ("", ".", "..") or Path(name).name != name:
            parser.error("Use folder names under --root, not paths.")
    root = args.root.expanduser().resolve()
    sessions = [(root / name).resolve() for name in args.sessions]
    merge_sessions(sessions, root / args.output)


if __name__ == "__main__":
    main()
