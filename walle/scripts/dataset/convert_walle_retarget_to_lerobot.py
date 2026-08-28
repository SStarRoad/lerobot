#!/usr/bin/env python3
"""Convert the full Walle retarget JSON dataset to LeRobot Dataset v3.0.

The source dataset already defines one semantically labelled motion clip per
sample.  This converter therefore preserves the source boundary exactly:

    one ``walle.retarget.sample.v1`` JSON file -> one LeRobot episode

The LeRobot dataset contains the 13-channel human-readable MiniWalle action
curve and its natural-language task.  Source provenance and the original
train/val/test assignment are retained in ``meta/source_episodes.parquet``.

Episodes are written in train/val/test order so the original splits can also
be represented by contiguous ranges in ``meta/info.json``.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np


ACTION_CHANNELS: tuple[str, ...] = (
    "left_eyebrow",
    "right_eyebrow",
    "left_eye",
    "right_eye",
    "head_pitch",
    "head_yaw",
    "neck",
    "left_shoulder_pitch",
    "right_shoulder_pitch",
    "left_shoulder_yaw",
    "right_shoulder_yaw",
    "linear_velocity",
    "angular_velocity",
)

ACTION_UNITS: tuple[str, ...] = (
    "degree",
    "degree",
    "degree",
    "degree",
    "degree",
    "degree",
    "degree",
    "degree",
    "degree",
    "degree",
    "degree",
    "meter/second",
    "degree/second",
)

SPLIT_ORDER: tuple[str, ...] = ("train", "val", "test")
SOURCE_DATASET_SCHEMA = "walle.retarget.dataset.v1"
SOURCE_SAMPLE_SCHEMA = "walle.retarget.sample.v1"
CONVERSION_SCHEMA = "walle.retarget.lerobot_conversion.v1"


@dataclass(frozen=True)
class ManifestRow:
    """One source manifest record plus its stable original position."""

    original_index: int
    record: dict[str, Any]

    @property
    def split(self) -> str:
        return str(self.record["split"])


def read_json(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return value


def read_manifest(path: Path) -> list[ManifestRow]:
    rows: list[ManifestRow] = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                raise ValueError(f"Manifest line {line_number} is not a JSON object")
            rows.append(ManifestRow(original_index=len(rows), record=value))
    return rows


def select_manifest_rows(
    rows: Iterable[ManifestRow],
    *,
    requested_splits: set[str],
    limit: int | None,
) -> list[ManifestRow]:
    unknown = requested_splits - set(SPLIT_ORDER)
    if unknown:
        raise ValueError(f"Unknown split(s): {sorted(unknown)}")

    selected = [row for row in rows if row.split in requested_splits]
    rank = {split: index for index, split in enumerate(SPLIT_ORDER)}
    selected.sort(key=lambda row: (rank[row.split], row.original_index))
    if limit is not None:
        if limit <= 0:
            raise ValueError("--limit must be positive")
        selected = selected[:limit]
    return selected


def parse_action_payload(sample: dict[str, Any], *, source_path: Path) -> np.ndarray:
    if sample.get("schema") != SOURCE_SAMPLE_SCHEMA:
        raise ValueError(
            f"{source_path}: expected schema {SOURCE_SAMPLE_SCHEMA!r}, got {sample.get('schema')!r}"
        )

    action = sample.get("walle_action")
    if not isinstance(action, dict):
        raise ValueError(f"{source_path}: missing walle_action object")
    if tuple(action.get("channels", ())) != ACTION_CHANNELS:
        raise ValueError(f"{source_path}: action channel order does not match the canonical schema")

    payload = action.get("payload")
    if not isinstance(payload, list) or not payload:
        raise ValueError(f"{source_path}: action payload must be a non-empty list")

    values = np.empty((len(payload), len(ACTION_CHANNELS)), dtype=np.float32)
    for frame_index, frame in enumerate(payload):
        expected_wire_index = frame_index + 1
        if not isinstance(frame, dict) or frame.get("index") != expected_wire_index:
            raise ValueError(
                f"{source_path}: payload frame {frame_index} has invalid wire index "
                f"{frame.get('index') if isinstance(frame, dict) else None!r}"
            )
        text = frame.get("angle")
        if not isinstance(text, str):
            raise ValueError(f"{source_path}: payload frame {frame_index} has no angle string")
        parts = text.split(":")
        if len(parts) != len(ACTION_CHANNELS):
            raise ValueError(
                f"{source_path}: payload frame {frame_index} has {len(parts)} channels, "
                f"expected {len(ACTION_CHANNELS)}"
            )
        try:
            values[frame_index] = [float(part) for part in parts]
        except ValueError as exc:
            raise ValueError(f"{source_path}: non-numeric action at frame {frame_index}") from exc

    if not np.isfinite(values).all():
        raise ValueError(f"{source_path}: action payload contains NaN or infinity")
    return values


def get_task_text(sample: dict[str, Any], *, source_path: Path) -> str:
    description = sample.get("action_description")
    task = description.get("text") if isinstance(description, dict) else None
    if not isinstance(task, str) or not task.strip():
        raise ValueError(f"{source_path}: missing non-empty action_description.text")
    return task.strip()


def make_episode_data(
    *,
    episode_index: int,
    actions: np.ndarray,
    task: str,
    fps: int,
    feature_keys: Iterable[str],
) -> dict[str, Any]:
    """Build the pre-batched structure accepted by LeRobot ``save_episode``."""

    frame_count = int(actions.shape[0])
    episode = {key: [] for key in feature_keys}
    episode.update(
        {
            "size": frame_count,
            "task": [task] * frame_count,
            "episode_index": episode_index,
            "frame_index": np.arange(frame_count, dtype=np.int64),
            "timestamp": np.arange(frame_count, dtype=np.float32) / float(fps),
            "action": actions,
        }
    )
    return episode


def split_ranges(rows: Iterable[ManifestRow]) -> dict[str, str]:
    counts = Counter(row.split for row in rows)
    ranges: dict[str, str] = {}
    start = 0
    for split in SPLIT_ORDER:
        count = counts.get(split, 0)
        if count:
            ranges[split] = f"{start}:{start + count}"
            start += count
    return ranges


def source_metadata_row(
    *,
    episode_index: int,
    manifest_row: ManifestRow,
    sample: dict[str, Any],
    task: str,
    frame_count: int,
) -> dict[str, Any]:
    record = manifest_row.record
    source = sample.get("source") if isinstance(sample.get("source"), dict) else {}
    description = (
        sample.get("action_description")
        if isinstance(sample.get("action_description"), dict)
        else {}
    )
    return {
        "episode_index": episode_index,
        "source_manifest_index": manifest_row.original_index,
        "source_id": str(record.get("id", sample.get("id", ""))),
        "source_split": manifest_row.split,
        "source_dataset_key": str(record.get("dataset_key", source.get("dataset_key", ""))),
        "source_dataset_name": str(record.get("dataset_name", source.get("dataset_name", ""))),
        "source_relative_path": str(record.get("source_relative_path", source.get("relative_path", ""))),
        "source_sample_path": str(record.get("sample_path", "")),
        "source_sha256": str(record.get("source_sha256", source.get("sha256", ""))),
        "source_sample_sha256": str(record.get("sample_sha256", "")),
        "source_action_label": str(record.get("action_label", description.get("label", ""))),
        "task": task,
        "length": frame_count,
        "duration_seconds": float(record.get("duration_seconds", frame_count / 10.0)),
    }


def write_sidecars(
    *,
    output_root: Path,
    input_root: Path,
    repo_id: str,
    fps: int,
    source_rows: list[dict[str, Any]],
    splits: dict[str, str],
    elapsed_seconds: float,
) -> None:
    import pandas as pd

    meta_dir = output_root / "meta"
    pd.DataFrame(source_rows).to_parquet(meta_dir / "source_episodes.parquet", index=False)

    conversion = {
        "schema": CONVERSION_SCHEMA,
        "source_root": str(input_root.resolve()),
        "source_schema": SOURCE_DATASET_SCHEMA,
        "source_sample_schema": SOURCE_SAMPLE_SCHEMA,
        "target_format": "LeRobot Dataset v3.0",
        "repo_id": repo_id,
        "episode_policy": "one source sample equals one LeRobot episode",
        "fps": fps,
        "action_channels": list(ACTION_CHANNELS),
        "action_units": list(ACTION_UNITS),
        "splits": splits,
        "total_episodes": len(source_rows),
        "total_frames": sum(int(row["length"]) for row in source_rows),
        "elapsed_seconds": elapsed_seconds,
    }
    (meta_dir / "conversion.json").write_text(
        json.dumps(conversion, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    readme = f"""---
tags:
- LeRobot
- MiniWalle
task_categories:
- robotics
---

# Walle Retarget Dataset — LeRobot v3.0

This is an action-only, language-conditioned motion dataset for MiniWalle.
Each source retarget sample is preserved as one LeRobot episode.

- Episodes: {len(source_rows)}
- Frames: {conversion['total_frames']}
- FPS: {fps}
- Action shape: [{len(ACTION_CHANNELS)}]
- Robot type: `miniwalle`
- Original splits: `{json.dumps(splits, ensure_ascii=False)}`

`action` uses human-readable physical values. Joint channels are degrees,
`linear_velocity` is metres per second, and `angular_velocity` is degrees per
second. This dataset contains no camera observations or measured robot state.

Original source mapping, hashes and split membership are stored in
`meta/source_episodes.parquet`; conversion details are in
`meta/conversion.json`.
"""
    (output_root / "README.md").write_text(readme, encoding="utf-8")


def convert(args: argparse.Namespace) -> None:
    import datasets

    from lerobot.datasets.io_utils import write_info
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    datasets.disable_progress_bars()

    input_root = args.input_root.resolve()
    output_root = args.output_root.resolve()
    manifest_path = input_root / "manifest.jsonl"
    dataset_path = input_root / "dataset.json"

    if not manifest_path.is_file() or not dataset_path.is_file():
        raise FileNotFoundError(f"{input_root} is missing manifest.jsonl or dataset.json")
    dataset_metadata = read_json(dataset_path)
    if dataset_metadata.get("schema") != SOURCE_DATASET_SCHEMA:
        raise ValueError(
            f"Expected source schema {SOURCE_DATASET_SCHEMA!r}, got {dataset_metadata.get('schema')!r}"
        )

    source_fps = float(dataset_metadata["target_fps"])
    fps = int(round(source_fps))
    if not math.isclose(source_fps, fps, abs_tol=1e-9):
        raise ValueError(f"LeRobot requires integer fps, got {source_fps}")

    all_rows = read_manifest(manifest_path)
    selected = select_manifest_rows(
        all_rows,
        requested_splits=set(args.splits),
        limit=args.limit,
    )
    if not selected:
        raise ValueError("No manifest rows selected")

    # LeRobotDataset.create intentionally requires a brand-new root so it can
    # never overwrite a partial or existing dataset.
    if output_root.exists():
        raise FileExistsError(f"Output path already exists: {output_root}")
    output_root.parent.mkdir(parents=True, exist_ok=True)

    features = {
        "action": {
            "dtype": "float32",
            "shape": (len(ACTION_CHANNELS),),
            "names": list(ACTION_CHANNELS),
            "info": {
                "units": list(ACTION_UNITS),
                "value_space": "physical: joint deg, linear m/s, angular deg/s",
                "source_schema": "miniwalle.motion.protocol_v3_human_readable",
            },
        }
    }
    dataset = LeRobotDataset.create(
        repo_id=args.repo_id,
        fps=fps,
        features=features,
        root=output_root,
        robot_type="miniwalle",
        use_videos=False,
        metadata_buffer_size=args.metadata_buffer_size,
        data_files_size_in_mb=args.data_files_size_mb,
    )

    # Avoid rewriting an ever-growing tasks.parquet for every unique caption.
    tasks: list[str] = []
    seen_tasks: set[str] = set()
    for row in selected:
        sample_path = input_root / str(row.record["sample_path"])
        task = get_task_text(read_json(sample_path), source_path=sample_path)
        if task not in seen_tasks:
            seen_tasks.add(task)
            tasks.append(task)
    dataset.meta.save_episode_tasks(tasks)

    source_rows: list[dict[str, Any]] = []
    started = time.monotonic()
    last_report = started
    try:
        for episode_index, manifest_row in enumerate(selected):
            sample_path = input_root / str(manifest_row.record["sample_path"])
            sample = read_json(sample_path)
            actions = parse_action_payload(sample, source_path=sample_path)
            task = get_task_text(sample, source_path=sample_path)

            expected_frames = int(manifest_row.record["target_frame_count"])
            if len(actions) != expected_frames:
                raise ValueError(
                    f"{sample_path}: manifest declares {expected_frames} frames, got {len(actions)}"
                )
            sample_fps = float(manifest_row.record["target_fps"])
            if not math.isclose(sample_fps, fps, abs_tol=1e-9):
                raise ValueError(f"{sample_path}: expected {fps} fps, got {sample_fps}")

            episode_data = make_episode_data(
                episode_index=episode_index,
                actions=actions,
                task=task,
                fps=fps,
                feature_keys=dataset.meta.features,
            )
            dataset.save_episode(episode_data=episode_data)
            source_rows.append(
                source_metadata_row(
                    episode_index=episode_index,
                    manifest_row=manifest_row,
                    sample=sample,
                    task=task,
                    frame_count=len(actions),
                )
            )

            completed = episode_index + 1
            now = time.monotonic()
            if completed == len(selected) or completed % args.log_every == 0 or now - last_report >= 30:
                elapsed = max(now - started, 1e-9)
                print(
                    f"converted {completed}/{len(selected)} episodes "
                    f"({completed / elapsed:.1f} episodes/s)",
                    flush=True,
                )
                last_report = now
    finally:
        dataset.finalize()

    splits = split_ranges(selected)
    dataset.meta.info.splits = splits
    write_info(dataset.meta.info, output_root)
    elapsed = time.monotonic() - started
    write_sidecars(
        output_root=output_root,
        input_root=input_root,
        repo_id=args.repo_id,
        fps=fps,
        source_rows=source_rows,
        splits=splits,
        elapsed_seconds=elapsed,
    )
    print(
        f"complete: {len(source_rows)} episodes, "
        f"{sum(row['length'] for row in source_rows)} frames, {elapsed:.1f}s -> {output_root}",
        flush=True,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_root", type=Path)
    parser.add_argument("output_root", type=Path)
    parser.add_argument("--repo-id", default="kirby/walle-retarget-dataset-full-v1")
    parser.add_argument("--splits", nargs="+", choices=SPLIT_ORDER, default=list(SPLIT_ORDER))
    parser.add_argument("--limit", type=int)
    parser.add_argument("--metadata-buffer-size", type=int, default=1000)
    parser.add_argument("--data-files-size-mb", type=int, default=100)
    parser.add_argument("--log-every", type=int, default=250)
    return parser


def main() -> None:
    try:
        convert(build_parser().parse_args())
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        raise


if __name__ == "__main__":
    main()
