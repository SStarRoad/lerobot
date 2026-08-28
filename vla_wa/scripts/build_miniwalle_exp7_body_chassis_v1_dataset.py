#!/usr/bin/env python
"""Derive the MiniWalle Exp7 dataset as 15-D body+chassis data.

The source Exp7 dataset is upper-body only (13-D) and contains embedded black
images.  This script creates a new LeRobot dataset with state/action expanded
to the canonical 15-D ``body_chassis_v1`` profile and no visual feature.  The
training script injects black visual tensors for this dataset at runtime.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

os.environ.setdefault("HF_DATASETS_CACHE", "/tmp/hf_datasets")
os.environ.setdefault("HF_HOME", str(REPO_ROOT / ".cache/huggingface"))

from lerobot.datasets.dataset_metadata import LeRobotDatasetMetadata  # noqa: E402
from vla_wa.robot_schema.miniwalle_schema import ACTION_PROFILES, STATE_PROFILES  # noqa: E402


SOURCE_ROOT = REPO_ROOT / "vla_wa/data/lerobot_dataset/miniwalle_dance_atomic_instruction_aligned_v2_plus_absolute_pose_v2"
SOURCE_REPO_ID = "local/miniwalle_dance_atomic_instruction_aligned_v2_plus_absolute_pose_v2"
OUTPUT_ROOT = REPO_ROOT / "vla_wa/data/lerobot_dataset/miniwalle_exp7_body_chassis_v1_blackmock"
OUTPUT_REPO_ID = "local/miniwalle_exp7_body_chassis_v1_blackmock"

STATE_KEY = "observation.state"
ACTION_KEY = "action"
IMAGE_KEY = "observation.images.context"
PROFILE = "body_chassis_v1"
TARGET_STATE_NAMES = list(STATE_PROFILES[PROFILE])
TARGET_ACTION_NAMES = list(ACTION_PROFILES[PROFILE])
VECTOR_KEYS = (STATE_KEY, ACTION_KEY)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, default=SOURCE_ROOT)
    parser.add_argument("--source-repo-id", default=SOURCE_REPO_ID)
    parser.add_argument("--output-root", type=Path, default=OUTPUT_ROOT)
    parser.add_argument("--output-repo-id", default=OUTPUT_REPO_ID)
    parser.add_argument("--batch-size", type=int, default=50_000)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    validate_source(args)
    prepare_output(args.output_root, overwrite=args.overwrite)

    print(f"source={args.source_root}")
    print(f"output={args.output_root}")
    write_info(args.source_root, args.output_root)
    write_stats(args.source_root, args.output_root)
    transform_data_files(args.source_root, args.output_root, batch_size=args.batch_size)
    transform_episode_metadata(args.source_root, args.output_root)
    copy_metadata_sidecars(args.source_root, args.output_root)
    validate_output(args)


def validate_source(args: argparse.Namespace) -> None:
    if not args.source_root.exists():
        raise FileNotFoundError(args.source_root)
    meta = LeRobotDatasetMetadata(args.source_repo_id, root=args.source_root)
    state_feature = meta.features.get(STATE_KEY)
    action_feature = meta.features.get(ACTION_KEY)
    if state_feature is None or action_feature is None:
        raise ValueError("source dataset must contain observation.state and action")
    if list(state_feature.get("shape", [])) != [13] or list(action_feature.get("shape", [])) != [13]:
        raise ValueError(
            f"expected 13-D source state/action, got state={state_feature} action={action_feature}"
        )
    if list(state_feature.get("names", [])) != TARGET_STATE_NAMES[:13]:
        raise ValueError("source state names do not match MiniWalle upper-body order")
    if list(action_feature.get("names", [])) != TARGET_ACTION_NAMES[:13]:
        raise ValueError("source action names do not match MiniWalle upper-body order")


def prepare_output(output_root: Path, *, overwrite: bool) -> None:
    if output_root.exists():
        if not overwrite:
            raise FileExistsError(f"{output_root} exists; pass --overwrite to replace it")
        shutil.rmtree(output_root)
    (output_root / "data").mkdir(parents=True, exist_ok=True)
    (output_root / "meta").mkdir(parents=True, exist_ok=True)


def write_info(source_root: Path, output_root: Path) -> None:
    info_path = source_root / "meta/info.json"
    info = json.loads(info_path.read_text(encoding="utf-8"))
    features = dict(info["features"])
    features.pop(IMAGE_KEY, None)
    features[STATE_KEY] = {
        "dtype": "float32",
        "shape": [len(TARGET_STATE_NAMES)],
        "names": TARGET_STATE_NAMES,
    }
    features[ACTION_KEY] = {
        "dtype": "float32",
        "shape": [len(TARGET_ACTION_NAMES)],
        "names": TARGET_ACTION_NAMES,
    }
    info["features"] = features
    info["video_path"] = None
    with (output_root / "meta/info.json").open("w", encoding="utf-8") as f:
        json.dump(info, f, ensure_ascii=False, indent=2)


def write_stats(source_root: Path, output_root: Path) -> None:
    stats = json.loads((source_root / "meta/stats.json").read_text(encoding="utf-8"))
    stats.pop(IMAGE_KEY, None)
    for key in VECTOR_KEYS:
        stats[key] = expand_vector_stats(stats[key])
    with (output_root / "meta/stats.json").open("w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)


def expand_vector_stats(stats: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for stat_name, value in stats.items():
        if stat_name == "count":
            out[stat_name] = value
        elif is_vector_stat(value, expected_dim=13):
            out[stat_name] = [float(item) for item in value]
            out[stat_name].extend([0.0, 0.0])
        else:
            out[stat_name] = value
    return out


def is_vector_stat(value: Any, *, expected_dim: int) -> bool:
    return isinstance(value, list) and len(value) == expected_dim and all(isinstance(x, (int, float)) for x in value)


def transform_data_files(source_root: Path, output_root: Path, *, batch_size: int) -> None:
    data_files = sorted((source_root / "data").glob("*/*.parquet"))
    if not data_files:
        raise FileNotFoundError(source_root / "data")
    for source_path in data_files:
        rel_path = source_path.relative_to(source_root)
        output_path = output_root / rel_path
        output_path.parent.mkdir(parents=True, exist_ok=True)
        transform_data_file(source_path, output_path, batch_size=batch_size)
        print(f"wrote {rel_path}")


def transform_data_file(source_path: Path, output_path: Path, *, batch_size: int) -> None:
    parquet = pq.ParquetFile(source_path)
    writer: pq.ParquetWriter | None = None
    try:
        for batch in parquet.iter_batches(batch_size=batch_size):
            names: list[str] = []
            arrays: list[pa.Array] = []
            for name, array in zip(batch.schema.names, batch.columns, strict=True):
                if name == IMAGE_KEY:
                    continue
                if name in VECTOR_KEYS:
                    array = expand_fixed_size_vector(array, source_dim=13, target_dim=15)
                names.append(name)
                arrays.append(array)
            out_batch = pa.RecordBatch.from_arrays(arrays, names=names)
            if writer is None:
                writer = pq.ParquetWriter(output_path, out_batch.schema, compression="snappy", use_dictionary=True)
            writer.write_batch(out_batch)
    finally:
        if writer is not None:
            writer.close()


def expand_fixed_size_vector(array: pa.Array, *, source_dim: int, target_dim: int) -> pa.FixedSizeListArray:
    if not pa.types.is_fixed_size_list(array.type):
        raise TypeError(f"expected FixedSizeListArray, got {array.type}")
    if array.type.list_size != source_dim:
        raise ValueError(f"expected vector dim {source_dim}, got {array.type.list_size}")
    values = np.asarray(array.values.to_numpy(zero_copy_only=False), dtype=np.float32)
    values = values.reshape(len(array), source_dim)
    expanded = np.zeros((len(array), target_dim), dtype=np.float32)
    expanded[:, :source_dim] = values
    return pa.FixedSizeListArray.from_arrays(pa.array(expanded.reshape(-1), type=pa.float32()), target_dim)


def transform_episode_metadata(source_root: Path, output_root: Path) -> None:
    episode_files = sorted((source_root / "meta/episodes").glob("*/*.parquet"))
    if not episode_files:
        raise FileNotFoundError(source_root / "meta/episodes")
    for source_path in episode_files:
        rel_path = source_path.relative_to(source_root)
        output_path = output_root / rel_path
        output_path.parent.mkdir(parents=True, exist_ok=True)
        table = pq.read_table(source_path)
        data = table.to_pydict()
        out = {
            name: values
            for name, values in data.items()
            if not name.startswith(f"stats/{IMAGE_KEY}/")
        }
        for key in VECTOR_KEYS:
            prefix = f"stats/{key}/"
            for name, values in list(out.items()):
                if name.startswith(prefix) and not name.endswith("/count"):
                    out[name] = [expand_vector(value) for value in values]
        pq.write_table(pa.Table.from_pydict(out), output_path, compression="snappy", use_dictionary=True)


def expand_vector(value: Any) -> Any:
    if not isinstance(value, list) or len(value) != 13:
        return value
    return [float(item) for item in value] + [0.0, 0.0]


def copy_metadata_sidecars(source_root: Path, output_root: Path) -> None:
    shutil.copy2(source_root / "meta/tasks.parquet", output_root / "meta/tasks.parquet")
    for name in ["aligned_sampling.json", "README.md"]:
        source_path = source_root / "meta" / name
        if source_path.exists():
            shutil.copy2(source_path, output_root / "meta" / name)


def validate_output(args: argparse.Namespace) -> None:
    meta = LeRobotDatasetMetadata(args.output_repo_id, root=args.output_root)
    state_feature = meta.features[STATE_KEY]
    action_feature = meta.features[ACTION_KEY]
    if list(state_feature["shape"]) != [15] or list(action_feature["shape"]) != [15]:
        raise ValueError(f"invalid output features: {state_feature} {action_feature}")
    if IMAGE_KEY in meta.features:
        raise ValueError(f"{IMAGE_KEY} should not be present in output features")
    for key in VECTOR_KEYS:
        for stat_name, value in meta.stats[key].items():
            if stat_name == "count":
                continue
            if value.shape != (15,):
                raise ValueError(f"{key}/{stat_name} has shape {value.shape}, expected (15,)")
            if float(value[-1]) != 0.0 or float(value[-2]) != 0.0:
                raise ValueError(f"{key}/{stat_name} chassis stats are not zero")
    print(
        f"{args.output_repo_id}: root={args.output_root} episodes={meta.total_episodes} "
        f"frames={meta.total_frames} tasks={meta.total_tasks} fps={meta.fps}"
    )


if __name__ == "__main__":
    main()
