#!/usr/bin/env python3
"""Validate a Walle LeRobot v3 conversion against its source JSON dataset."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from convert_walle_retarget_to_lerobot import ACTION_CHANNELS, parse_action_payload, read_json


EXPECTED_SPLIT_COUNTS = {"train": 26564, "val": 3592, "test": 852}
EXPECTED_SPLITS = {"train": "0:26564", "val": "26564:30156", "test": "30156:31008"}


def require(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def validate(source_root: Path, dataset_root: Path, repo_id: str) -> None:
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    dataset = LeRobotDataset(repo_id, root=dataset_root)
    info = json.loads((dataset_root / "meta/info.json").read_text(encoding="utf-8"))
    source_meta = pd.read_parquet(dataset_root / "meta/source_episodes.parquet")
    conversion = json.loads((dataset_root / "meta/conversion.json").read_text(encoding="utf-8"))

    require(dataset.num_episodes == info["total_episodes"] == 31008, "episode count mismatch")
    require(dataset.num_frames == info["total_frames"] == 2122412, "frame count mismatch")
    require(dataset.fps == info["fps"] == 10, "fps mismatch")
    require(info["codebase_version"] == "v3.0", "not a LeRobot v3.0 dataset")
    require(info["splits"] == EXPECTED_SPLITS, f"unexpected split ranges: {info['splits']}")
    require(tuple(info["features"]["action"]["names"]) == ACTION_CHANNELS, "channel mismatch")
    require(info["features"]["action"]["shape"] == [13], "action shape mismatch")
    require(len(source_meta) == 31008, "source sidecar row count mismatch")
    require(
        source_meta.episode_index.tolist() == list(range(31008)),
        "source sidecar episode_index is not contiguous",
    )
    require(
        Counter(source_meta.source_split) == EXPECTED_SPLIT_COUNTS,
        f"unexpected source split counts: {Counter(source_meta.source_split)}",
    )
    for split, range_text in EXPECTED_SPLITS.items():
        start, stop = map(int, range_text.split(":"))
        require(
            set(source_meta.iloc[start:stop].source_split) == {split},
            f"split range {split} contains another split",
        )
    print("metadata and split checks: OK", flush=True)

    episodes = dataset.meta.episodes
    lengths = np.asarray(episodes["length"], dtype=np.int64)
    starts = np.asarray(episodes["dataset_from_index"], dtype=np.int64)
    stops = np.asarray(episodes["dataset_to_index"], dtype=np.int64)
    require(
        np.array_equal(np.asarray(episodes["episode_index"]), np.arange(31008)),
        "episode metadata indices are not contiguous",
    )
    require(starts[0] == 0 and stops[-1] == 2122412, "global frame endpoints mismatch")
    require(np.array_equal(starts[1:], stops[:-1]), "episode frame ranges have gaps or overlaps")
    require(np.array_equal(stops - starts, lengths), "episode range/length mismatch")
    require(int(lengths.sum()) == 2122412, "episode lengths do not sum to total frames")
    print("all episode boundary checks: OK", flush=True)

    row_count = 0
    next_index = 0
    action_min = np.full(13, np.inf)
    action_max = np.full(13, -np.inf)
    action_sum = np.zeros(13, dtype=np.float64)
    data_files = sorted((dataset_root / "data").glob("*/*.parquet"))
    for path in data_files:
        parquet = pq.ParquetFile(path)
        row_count += parquet.metadata.num_rows
        for batch in parquet.iter_batches(columns=["action", "index"], batch_size=65536):
            index = batch.column("index").to_numpy()
            require(int(index[0]) == next_index, f"global index gap before {path}")
            require(
                np.array_equal(index, np.arange(next_index, next_index + len(index))),
                f"non-contiguous global index in {path}",
            )
            next_index += len(index)
            action_column = batch.column("action")
            action = action_column.values.to_numpy().reshape(-1, 13).astype(np.float64, copy=False)
            action_min = np.minimum(action_min, action.min(axis=0))
            action_max = np.maximum(action_max, action.max(axis=0))
            action_sum += action.sum(axis=0)
    require(row_count == next_index == 2122412, "Parquet row count mismatch")
    np.testing.assert_allclose(action_min, dataset.meta.stats["action"]["min"], rtol=0, atol=1e-6)
    np.testing.assert_allclose(action_max, dataset.meta.stats["action"]["max"], rtol=0, atol=1e-6)
    np.testing.assert_allclose(
        action_sum / row_count, dataset.meta.stats["action"]["mean"], rtol=0, atol=2e-5
    )
    print(f"all {len(data_files)} data Parquet files and action stats: OK", flush=True)

    rng = np.random.default_rng(20260828)
    check_indices = {0, 1, 26563, 26564, 30155, 30156, 31007}
    check_indices.update(source_meta.nsmallest(3, "duration_seconds").episode_index.astype(int))
    check_indices.update(source_meta.nlargest(5, "duration_seconds").episode_index.astype(int))
    check_indices.update(int(i) for i in rng.choice(31008, size=20, replace=False))
    for episode_index in sorted(check_indices):
        row = source_meta.iloc[episode_index]
        sample_path = source_root / str(row.source_sample_path)
        sample = read_json(sample_path)
        expected = parse_action_payload(sample, source_path=sample_path)
        start, stop = int(starts[episode_index]), int(stops[episode_index])
        frame_slice = dataset.reader.hf_dataset[start:stop]
        actual = np.asarray(frame_slice["action"], dtype=np.float32)
        np.testing.assert_array_equal(actual, expected, err_msg=f"action mismatch: episode {episode_index}")
        require(
            np.array_equal(frame_slice["frame_index"], np.arange(len(expected))),
            f"frame_index mismatch: episode {episode_index}",
        )
        require(
            {int(value) for value in frame_slice["episode_index"]} == {episode_index},
            f"episode_index mismatch: episode {episode_index}",
        )
        require(
            dataset.meta.episodes[episode_index]["tasks"] == [str(row["task"])],
            f"task mismatch: episode {episode_index}",
        )
    print(f"{len(check_indices)} exact source JSON round-trip checks: OK", flush=True)

    windowed = LeRobotDataset(
        repo_id,
        root=dataset_root,
        delta_timestamps={"action": [index / 10 for index in range(16)]},
    )
    last_first_episode = int(stops[0] - 1)
    item = windowed[last_first_episode]
    require(tuple(item["action"].shape) == (16, 13), "unexpected action window shape")
    require(
        item["action_is_pad"].tolist() == [False] + [True] * 15,
        f"unexpected action padding mask: {item['action_is_pad'].tolist()}",
    )
    print("training-time 16-step action window/padding check: OK", flush=True)

    print("VALIDATION OK")
    print(f"episodes: {dataset.num_episodes}")
    print(f"frames: {dataset.num_frames}")
    print(f"tasks: {dataset.meta.total_tasks}")
    print(f"splits: {info['splits']}")
    print(f"data parquet files: {len(data_files)}")
    print(f"data rows: {row_count}")
    print(f"action min: {action_min.tolist()}")
    print(f"action max: {action_max.tolist()}")
    print(f"conversion elapsed seconds: {conversion['elapsed_seconds']}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source_root", type=Path)
    parser.add_argument("dataset_root", type=Path)
    parser.add_argument("--repo-id", default="kirby/walle-retarget-dataset-full-v1")
    args = parser.parse_args()
    validate(args.source_root.resolve(), args.dataset_root.resolve(), args.repo_id)


if __name__ == "__main__":
    main()
