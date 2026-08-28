#!/usr/bin/env python
"""Compile ``walle-retarget-dataset`` curves into a local LeRobot dataset.

The compiler deliberately keeps the source 13-D Protocol V3 Human Readable
values unchanged.  Dataset statistics are produced by LeRobot; normalization
and action unnormalization remain policy-processor responsibilities.

Each source sample becomes one LeRobot episode.  ``observation.state`` is a
realized-state proxy: the first state equals the first action and every later
state equals the preceding action.  No image feature is stored; MiniWalle
training can inject its mock visual observation at runtime.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, TextIO

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
for import_root in (REPO_ROOT / "src", REPO_ROOT):
    if str(import_root) not in sys.path:
        sys.path.insert(0, str(import_root))

if TYPE_CHECKING:
    from lerobot.datasets.lerobot_dataset import LeRobotDataset


ACTION = "action"
OBS_STATE = "observation.state"


SOURCE_DATASET_SCHEMA = "walle.retarget.dataset.v1"
SOURCE_SAMPLE_SCHEMA = "walle.retarget.sample.v1"
SOURCE_ACTION_SCHEMA = "miniwalle.motion.protocol_v3_human_readable"
CONVERSION_SCHEMA = "walle.retarget.lerobot_conversion.v1"

DEFAULT_INPUT = Path("/data/workspace/kirby/data/walle-retarget-dataset")
DEFAULT_OUTPUT = REPO_ROOT / "vla_wa/data/lerobot_dataset/walle_retarget_13d_v1"
DEFAULT_REPO_ID = "local/walle_retarget_13d_v1"

ACTION_NAMES: tuple[str, ...] = (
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
    "deg",
    "deg",
    "deg",
    "deg",
    "deg",
    "deg",
    "deg",
    "deg",
    "deg",
    "deg",
    "deg",
    "m/s",
    "deg/s",
)

# Protocol V3 Human Readable physical-domain limits.  These are validation
# bounds only: the compiler never clips or transforms a source value.
ACTION_LIMITS: tuple[tuple[float, float], ...] = (
    (0.0, 16.0),
    (0.0, 16.0),
    (0.0, 20.0),
    (0.0, 20.0),
    (-20.0, 20.0),
    (-80.0, 80.0),
    (3.0, 35.0),
    (0.0, 90.0),
    (0.0, 90.0),
    (-90.0, 0.0),
    (-90.0, 0.0),
    (-1.0, 1.0),
    (-100.0, 100.0),
)


@dataclass(frozen=True)
class ManifestRecord:
    """Manifest fields needed to locate and cross-check one source sample."""

    sample_id: str
    sample_path: str
    sample_sha256: str
    action_schema: str
    split: str
    dataset_key: str
    target_fps: float
    target_frame_count: int
    source_sha256: str | None


@dataclass(frozen=True)
class RetargetEpisode:
    """One validated source trajectory ready for LeRobot serialization."""

    sample_id: str
    sample_path: Path
    sample_relative_path: str
    sample_sha256: str
    source_dataset_key: str
    source_relative_path: str | None
    source_sha256: str | None
    source_split: str
    task: str
    fps: int
    source_duration_seconds: float
    actions: np.ndarray


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert walle.retarget.dataset.v1 into an unnormalized 13-D LeRobot dataset."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_INPUT,
        help="Source walle-retarget-dataset root containing dataset.json and manifest.jsonl.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help="New local LeRobot dataset root. The path must not already exist.",
    )
    parser.add_argument(
        "--repo-id",
        default=DEFAULT_REPO_ID,
        help="LeRobot repo_id written into dataset metadata.",
    )
    parser.add_argument(
        "--robot-type",
        default="miniwalle",
        help="Robot type written into LeRobot metadata.",
    )
    parser.add_argument(
        "--include-split",
        action="append",
        default=[],
        metavar="SPLIT",
        help="Only compile the given source split. Repeat to include multiple splits.",
    )
    parser.add_argument(
        "--skip-sample-hash-check",
        action="store_true",
        help="Skip manifest sample_sha256 verification. Structural validation is still performed.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate every selected source sample without writing a LeRobot dataset.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    dataset_meta, manifest_path, records = load_source_index(args.input)
    selected = filter_records(records, args.include_split)
    fps = infer_dataset_fps(selected)
    print_plan(args, dataset_meta, selected, fps)

    if args.dry_run:
        total_frames = 0
        for record in selected:
            episode = load_episode(
                args.input,
                record,
                verify_sample_hash=not args.skip_sample_hash_check,
            )
            if episode.fps != fps:
                raise ValueError(f"{episode.sample_path}: fps={episode.fps}, expected dataset fps={fps}")
            total_frames += len(episode.actions)
        print(f"Validated {len(selected)} episode(s), {total_frames} frame(s). No output was written.")
        return

    if args.output.exists():
        raise FileExistsError(f"{args.output} already exists; choose a new output path")

    # Keep LeRobot imports out of --dry-run so source-contract validation does
    # not require the training environment or its heavyweight ML dependencies.
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    features = build_lerobot_features()
    dataset = LeRobotDataset.create(
        repo_id=args.repo_id,
        fps=fps,
        features=features,
        root=args.output,
        robot_type=args.robot_type,
        use_videos=False,
    )

    episode_sidecar_tmp = args.output / "meta/walle_retarget_episodes.jsonl.tmp"
    episode_sidecar = args.output / "meta/walle_retarget_episodes.jsonl"
    total_frames = 0
    try:
        with episode_sidecar_tmp.open("w", encoding="utf-8") as sidecar_handle:
            for episode_index, record in enumerate(selected):
                episode = load_episode(
                    args.input,
                    record,
                    verify_sample_hash=not args.skip_sample_hash_check,
                )
                if episode.fps != fps:
                    raise ValueError(f"{episode.sample_path}: fps={episode.fps}, expected dataset fps={fps}")
                write_episode(dataset, episode)
                dataset.save_episode()
                write_episode_sidecar(sidecar_handle, episode_index, episode)
                total_frames += len(episode.actions)
        dataset.finalize()
        episode_sidecar_tmp.replace(episode_sidecar)
        write_conversion_metadata(
            args.output,
            args=args,
            dataset_meta=dataset_meta,
            manifest_path=manifest_path,
            episode_count=len(selected),
            frame_count=total_frames,
            fps=fps,
        )
    except Exception:
        if dataset.has_pending_frames():
            dataset.clear_episode_buffer(delete_images=True)
        raise

    print(f"Wrote {len(selected)} episode(s), {total_frames} frame(s) to {args.output}.")


def load_source_index(source_root: Path) -> tuple[dict[str, Any], Path, list[ManifestRecord]]:
    """Load and validate dataset-level metadata plus the complete manifest."""

    source_root = source_root.resolve()
    dataset_path = source_root / "dataset.json"
    dataset_meta = read_json_object(dataset_path)
    require_equal(dataset_meta.get("schema"), SOURCE_DATASET_SCHEMA, f"{dataset_path}:schema")
    require_equal(dataset_meta.get("sample_schema"), SOURCE_SAMPLE_SCHEMA, f"{dataset_path}:sample_schema")
    require_equal(dataset_meta.get("action_schema"), SOURCE_ACTION_SCHEMA, f"{dataset_path}:action_schema")

    manifest_name = require_non_empty_string(dataset_meta.get("manifest"), f"{dataset_path}:manifest")
    manifest_path = resolve_dataset_member(source_root, manifest_name, f"{dataset_path}:manifest")
    records = load_manifest(manifest_path)
    expected_count = require_non_negative_int(
        dataset_meta.get("sample_count"), f"{dataset_path}:sample_count"
    )
    if expected_count != len(records):
        raise ValueError(
            f"{dataset_path}: sample_count={expected_count}, but manifest contains {len(records)} entries"
        )
    if not records:
        raise ValueError(f"{manifest_path}: manifest is empty")
    return dataset_meta, manifest_path, records


def load_manifest(path: Path) -> list[ManifestRecord]:
    """Read manifest JSONL and reject duplicate IDs or sample paths."""

    require_file(path)
    records: list[ManifestRecord] = []
    seen_ids: set[str] = set()
    seen_paths: set[str] = set()
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                raw = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_number}: invalid JSON") from exc
            raw = require_dict(raw, f"{path}:{line_number}")
            record = parse_manifest_record(raw, f"{path}:{line_number}")
            if record.sample_id in seen_ids:
                raise ValueError(f"{path}:{line_number}: duplicate id {record.sample_id!r}")
            if record.sample_path in seen_paths:
                raise ValueError(f"{path}:{line_number}: duplicate sample_path {record.sample_path!r}")
            seen_ids.add(record.sample_id)
            seen_paths.add(record.sample_path)
            records.append(record)
    return records


def parse_manifest_record(raw: dict[str, Any], location: str) -> ManifestRecord:
    source_sha256 = raw.get("source_sha256")
    if source_sha256 is not None:
        source_sha256 = require_sha256(source_sha256, f"{location}:source_sha256")
    return ManifestRecord(
        sample_id=require_non_empty_string(raw.get("id"), f"{location}:id"),
        sample_path=require_non_empty_string(raw.get("sample_path"), f"{location}:sample_path"),
        sample_sha256=require_sha256(raw.get("sample_sha256"), f"{location}:sample_sha256"),
        action_schema=require_non_empty_string(raw.get("action_schema"), f"{location}:action_schema"),
        split=require_non_empty_string(raw.get("split"), f"{location}:split"),
        dataset_key=require_non_empty_string(raw.get("dataset_key"), f"{location}:dataset_key"),
        target_fps=require_positive_float(raw.get("target_fps"), f"{location}:target_fps"),
        target_frame_count=require_positive_int(
            raw.get("target_frame_count"), f"{location}:target_frame_count"
        ),
        source_sha256=source_sha256,
    )


def filter_records(records: list[ManifestRecord], included_splits: list[str]) -> list[ManifestRecord]:
    if not included_splits:
        return records
    wanted = {split.strip() for split in included_splits if split.strip()}
    if not wanted:
        raise ValueError("--include-split must contain a non-empty split name")
    selected = [record for record in records if record.split in wanted]
    if not selected:
        available = sorted({record.split for record in records})
        raise ValueError(f"no samples matched splits {sorted(wanted)}; available splits: {available}")
    return selected


def infer_dataset_fps(records: list[ManifestRecord]) -> int:
    """Require one shared integer FPS; this compiler never resamples curves."""

    if not records:
        raise ValueError("no source samples selected")
    values = {integer_fps(record.target_fps, "manifest target_fps") for record in records}
    if len(values) != 1:
        raise ValueError(f"mixed target_fps is not supported without resampling: {sorted(values)}")
    return next(iter(values))


def load_episode(
    source_root: Path,
    record: ManifestRecord,
    *,
    verify_sample_hash: bool,
) -> RetargetEpisode:
    """Load one self-contained sample and decode its physical-domain trajectory."""

    source_root = source_root.resolve()
    sample_path = resolve_dataset_member(source_root, record.sample_path, "manifest sample_path")
    require_file(sample_path)
    if verify_sample_hash:
        actual_sha256 = sha256_file(sample_path)
        if actual_sha256 != record.sample_sha256:
            raise ValueError(
                f"{sample_path}: sha256 mismatch, manifest={record.sample_sha256}, actual={actual_sha256}"
            )

    sample = read_json_object(sample_path)
    require_equal(sample.get("schema"), SOURCE_SAMPLE_SCHEMA, f"{sample_path}:schema")
    require_equal(sample.get("id"), record.sample_id, f"{sample_path}:id")
    require_equal(sample.get("split"), record.split, f"{sample_path}:split")
    require_equal(record.action_schema, SOURCE_ACTION_SCHEMA, f"{sample_path}:manifest action_schema")

    source = require_dict(sample.get("source"), f"{sample_path}:source")
    require_equal(source.get("dataset_key"), record.dataset_key, f"{sample_path}:source.dataset_key")
    source_sha256 = optional_sha256(source.get("sha256"), f"{sample_path}:source.sha256")
    if record.source_sha256 is not None and source_sha256 != record.source_sha256:
        raise ValueError(f"{sample_path}: source.sha256={source_sha256!r}, manifest={record.source_sha256!r}")

    retarget = require_dict(sample.get("retarget"), f"{sample_path}:retarget")
    require_equal(list(retarget.get("channels", [])), list(ACTION_NAMES), f"{sample_path}:retarget.channels")
    retarget_fps = require_positive_float(retarget.get("target_fps"), f"{sample_path}:retarget.target_fps")
    retarget_frames = require_positive_int(
        retarget.get("target_frame_count"), f"{sample_path}:retarget.target_frame_count"
    )
    source_duration = require_non_negative_float(
        retarget.get("duration_seconds"), f"{sample_path}:retarget.duration_seconds"
    )

    walle_action = require_dict(sample.get("walle_action"), f"{sample_path}:walle_action")
    actions, fps = decode_walle_action(walle_action, sample_path)
    if fps != integer_fps(record.target_fps, f"{sample_path}:manifest target_fps"):
        raise ValueError(f"{sample_path}: action fps={fps}, manifest target_fps={record.target_fps}")
    if fps != integer_fps(retarget_fps, f"{sample_path}:retarget.target_fps"):
        raise ValueError(f"{sample_path}: action fps={fps}, retarget target_fps={retarget_fps}")
    if len(actions) != record.target_frame_count or len(actions) != retarget_frames:
        raise ValueError(
            f"{sample_path}: payload has {len(actions)} frames, manifest={record.target_frame_count}, "
            f"retarget={retarget_frames}"
        )

    compiled_duration = (len(actions) - 1) / fps
    if abs(source_duration - compiled_duration) > 0.5 / fps + 1e-6:
        raise ValueError(
            f"{sample_path}: duration_seconds={source_duration} is inconsistent with "
            f"{len(actions)} frames at {fps} fps"
        )

    description = require_dict(sample.get("action_description"), f"{sample_path}:action_description")
    task = task_from_description(description, sample_path)
    source_relative_path = optional_non_empty_string(source.get("relative_path"))

    return RetargetEpisode(
        sample_id=record.sample_id,
        sample_path=sample_path,
        sample_relative_path=record.sample_path,
        sample_sha256=record.sample_sha256,
        source_dataset_key=record.dataset_key,
        source_relative_path=source_relative_path,
        source_sha256=source_sha256,
        source_split=record.split,
        task=task,
        fps=fps,
        source_duration_seconds=source_duration,
        actions=actions,
    )


def decode_walle_action(payload: dict[str, Any], sample_path: Path) -> tuple[np.ndarray, int]:
    """Decode colon-separated Protocol V3 rows without changing their values."""

    location = f"{sample_path}:walle_action"
    require_equal(payload.get("schema"), SOURCE_ACTION_SCHEMA, f"{location}.schema")
    require_equal(payload.get("type"), "multimodal_action", f"{location}.type")
    require_equal(payload.get("command"), "motor_control", f"{location}.command")
    require_equal(payload.get("control_mode"), "trajectory", f"{location}.control_mode")
    require_equal(list(payload.get("channels", [])), list(ACTION_NAMES), f"{location}.channels")
    fps = integer_fps(require_positive_float(payload.get("fps"), f"{location}.fps"), f"{location}.fps")
    rows = payload.get("payload")
    if not isinstance(rows, list) or not rows:
        raise ValueError(f"{location}.payload must be a non-empty list")

    decoded = np.empty((len(rows), len(ACTION_NAMES)), dtype=np.float32)
    for row_offset, raw_row in enumerate(rows):
        row_number = row_offset + 1
        row = require_dict(raw_row, f"{location}.payload[{row_offset}]")
        index = require_positive_int(row.get("index"), f"{location}.payload[{row_offset}].index")
        if index != row_number:
            raise ValueError(
                f"{location}.payload[{row_offset}].index={index}, expected contiguous one-based index {row_number}"
            )
        angle = require_non_empty_string(row.get("angle"), f"{location}.payload[{row_offset}].angle")
        parts = angle.split(":")
        if len(parts) != len(ACTION_NAMES):
            raise ValueError(
                f"{location}.payload[{row_offset}] has {len(parts)} values, expected {len(ACTION_NAMES)}"
            )
        for channel_index, (name, part, limits) in enumerate(
            zip(ACTION_NAMES, parts, ACTION_LIMITS, strict=True)
        ):
            try:
                value = float(part)
            except ValueError as exc:
                raise ValueError(f"{location}.payload[{row_offset}].{name} is not numeric: {part!r}") from exc
            if not math.isfinite(value):
                raise ValueError(f"{location}.payload[{row_offset}].{name} must be finite")
            lower, upper = limits
            if value < lower - 1e-6 or value > upper + 1e-6:
                raise ValueError(
                    f"{location}.payload[{row_offset}].{name}={value} outside [{lower}, {upper}]"
                )
            decoded[row_offset, channel_index] = value
    return decoded, fps


def task_from_description(description: dict[str, Any], sample_path: Path) -> str:
    """Prefer the full instruction text and fall back to the short label."""

    for key in ("text", "label"):
        value = description.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    raise ValueError(f"{sample_path}:action_description needs non-empty text or label")


def build_lerobot_features() -> dict[str, dict[str, object]]:
    feature = {
        "dtype": "float32",
        "shape": (len(ACTION_NAMES),),
        "names": list(ACTION_NAMES),
    }
    return {
        OBS_STATE: dict(feature),
        ACTION: dict(feature),
    }


def write_episode(dataset: LeRobotDataset, episode: RetargetEpisode) -> None:
    """Write one episode using previous action as the realized-state proxy."""

    state = episode.actions[0].copy()
    for action in episode.actions:
        dataset.add_frame(
            {
                OBS_STATE: state.copy(),
                ACTION: action.copy(),
                "task": episode.task,
            }
        )
        state = action


def write_episode_sidecar(handle: TextIO, episode_index: int, episode: RetargetEpisode) -> None:
    record = {
        "episode_index": episode_index,
        "sample_id": episode.sample_id,
        "sample_path": episode.sample_relative_path,
        "sample_sha256": episode.sample_sha256,
        "source_dataset_key": episode.source_dataset_key,
        "source_relative_path": episode.source_relative_path,
        "source_sha256": episode.source_sha256,
        "source_split": episode.source_split,
        "task": episode.task,
        "frames": len(episode.actions),
        "source_duration_seconds": episode.source_duration_seconds,
        "lerobot_duration_seconds": (len(episode.actions) - 1) / episode.fps,
    }
    handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")


def write_conversion_metadata(
    output: Path,
    *,
    args: argparse.Namespace,
    dataset_meta: dict[str, Any],
    manifest_path: Path,
    episode_count: int,
    frame_count: int,
    fps: int,
) -> None:
    """Write the minimal compilation contract and source provenance."""

    payload = {
        "schema": CONVERSION_SCHEMA,
        "source_dataset": {
            "name": dataset_meta.get("name"),
            "version": dataset_meta.get("version"),
            "dataset_schema": SOURCE_DATASET_SCHEMA,
            "sample_schema": SOURCE_SAMPLE_SCHEMA,
            "action_schema": SOURCE_ACTION_SCHEMA,
            "manifest": str(manifest_path.relative_to(args.input.resolve())),
            "manifest_sha256": sha256_file(manifest_path),
        },
        "output": {
            "repo_id": args.repo_id,
            "robot_type": args.robot_type,
            "episodes": episode_count,
            "frames": frame_count,
            "fps": fps,
        },
        "value_contract": {
            "stored_value_space": "miniwalle.motion.protocol_v3_human_readable physical values",
            "channel_units": dict(zip(ACTION_NAMES, ACTION_UNITS, strict=True)),
            "normalization_applied_during_conversion": False,
            "state_semantics": "state[0] = action[0]; state[t] = action[t-1] for t > 0",
            "resampling_applied": False,
            "terminal_velocity_modified": False,
        },
        "source_split_filter": args.include_split or None,
    }
    path = output / "meta/walle_retarget_conversion.json"
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def print_plan(
    args: argparse.Namespace,
    dataset_meta: dict[str, Any],
    records: list[ManifestRecord],
    fps: int,
) -> None:
    manifest_frames = sum(record.target_frame_count for record in records)
    sources: dict[str, int] = {}
    splits: dict[str, int] = {}
    for record in records:
        sources[record.dataset_key] = sources.get(record.dataset_key, 0) + 1
        splits[record.split] = splits.get(record.split, 0) + 1
    print(
        f"Source {dataset_meta.get('name', args.input.name)!r}: episodes={len(records)}, "
        f"manifest_frames={manifest_frames}, fps={fps}, action_dim={len(ACTION_NAMES)}"
    )
    print(f"Sources: {json.dumps(sources, ensure_ascii=False, sort_keys=True)}")
    print(f"Source splits: {json.dumps(splits, ensure_ascii=False, sort_keys=True)}")
    print(f"Stored values: {SOURCE_ACTION_SCHEMA} (physical, unnormalized)")
    print(f"Output: {args.output}")


def resolve_dataset_member(root: Path, relative_path: str, name: str) -> Path:
    """Resolve a portable dataset-relative path without allowing traversal."""

    candidate = (root / relative_path).resolve()
    try:
        candidate.relative_to(root)
    except ValueError as exc:
        raise ValueError(f"{name} escapes source dataset root: {relative_path!r}") from exc
    return candidate


def read_json_object(path: Path) -> dict[str, Any]:
    require_file(path)
    try:
        with path.open("r", encoding="utf-8") as handle:
            value = json.load(handle)
    except json.JSONDecodeError as exc:
        raise ValueError(f"{path}: invalid JSON") from exc
    return require_dict(value, str(path))


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def require_file(path: Path) -> None:
    if not path.is_file():
        raise FileNotFoundError(path)


def require_dict(value: object, name: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"{name} must be an object")
    return value


def require_equal(actual: object, expected: object, name: str) -> None:
    if actual != expected:
        raise ValueError(f"{name} must be {expected!r}, got {actual!r}")


def require_non_empty_string(value: object, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    return value.strip()


def optional_non_empty_string(value: object) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise ValueError("optional string value must be non-empty when present")
    return value.strip()


def require_sha256(value: object, name: str) -> str:
    text = require_non_empty_string(value, name).lower()
    if len(text) != 64 or any(char not in "0123456789abcdef" for char in text):
        raise ValueError(f"{name} must be a 64-character hexadecimal SHA256")
    return text


def optional_sha256(value: object, name: str) -> str | None:
    if value is None:
        return None
    return require_sha256(value, name)


def require_positive_float(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be numeric")
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise ValueError(f"{name} must be finite and positive")
    return number


def require_non_negative_float(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be numeric")
    number = float(value)
    if not math.isfinite(number) or number < 0:
        raise ValueError(f"{name} must be finite and non-negative")
    return number


def require_positive_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return value


def require_non_negative_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer")
    return value


def integer_fps(value: float, name: str) -> int:
    fps = int(round(value))
    if abs(value - fps) > 1e-6:
        raise ValueError(f"{name} must be an integer fps for LeRobot, got {value}")
    return fps


if __name__ == "__main__":
    main()
