#!/usr/bin/env python
"""构建 MiniWalle Experiment 8 的视觉 + body_chassis_v1 混合训练数据。

流程分三步：
1. 将 Exp7 使用的 13 维旧数据扩展为 15 维 body_chassis_v1，并写入 720p 黑色视频。
2. 将 Isaac v3 视觉导航数据转换为同一套 15 维 schema，并过滤短于阈值的 episode。
3. 按“旧数据在前、Isaac 数据在后”的顺序聚合，并保留旧数据 aligned sampling 侧车。
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
for import_root in (REPO_ROOT / "src", REPO_ROOT):
    if str(import_root) not in sys.path:
        sys.path.insert(0, str(import_root))

from lerobot.datasets.aggregate import aggregate_datasets  # noqa: E402
from lerobot.datasets.dataset_metadata import LeRobotDatasetMetadata  # noqa: E402
from lerobot.datasets.io_utils import write_info, write_stats, write_tasks  # noqa: E402
from lerobot.datasets.utils import DEFAULT_DATA_PATH, DEFAULT_EPISODES_PATH, DEFAULT_VIDEO_PATH  # noqa: E402
from lerobot.datasets.video_utils import get_video_info  # noqa: E402
from lerobot.utils.constants import ACTION, OBS_STATE  # noqa: E402
from vla_wa.robot_schema.miniwalle_schema import JOINT_ORDER, MiniWalleSchema  # noqa: E402
from vla_wa.scripts.convert_isaac_vla_v3_to_lerobot import (  # noqa: E402
    DEFAULT_INPUT as DEFAULT_ISAAC_INPUT,
    discover_episode_dirs,
    filter_short_episodes,
    load_episodes,
)
from vla_wa.scripts.convert_sim_to_lerobot import write_aligned_sampling_metadata  # noqa: E402


DEFAULT_IMAGE_KEY = "observation.images.context"
DEFAULT_OLD_ROOT = REPO_ROOT / (
    "vla_wa/data/lerobot_dataset/"
    "miniwalle_dance_atomic_instruction_aligned_v2_plus_absolute_pose_v2"
)
DEFAULT_OLD_REPO_ID = "local/miniwalle_dance_atomic_instruction_aligned_v2_plus_absolute_pose_v2"
DEFAULT_OLD_EXPANDED_ROOT = REPO_ROOT / (
    "vla_wa/data/lerobot_dataset/"
    "miniwalle_exp8_exp7_body_chassis_v1_dummy720_video"
)
DEFAULT_OLD_EXPANDED_REPO_ID = "local/miniwalle_exp8_exp7_body_chassis_v1_dummy720_video"
DEFAULT_ISAAC_ROOT = REPO_ROOT / (
    "vla_wa/data/lerobot_dataset/"
    "miniwalle_exp8_isaac_vla_v3_visual_body_chassis_v1_min1s"
)
DEFAULT_ISAAC_REPO_ID = "local/miniwalle_exp8_isaac_vla_v3_visual_body_chassis_v1_min1s"
DEFAULT_MIXED_ROOT = REPO_ROOT / (
    "vla_wa/data/lerobot_dataset/"
    "miniwalle_exp8_exp7_plus_isaac_visual_body_chassis_v1"
)
DEFAULT_MIXED_REPO_ID = "local/miniwalle_exp8_exp7_plus_isaac_visual_body_chassis_v1"
CONVERT_ISAAC_SCRIPT = REPO_ROOT / "vla_wa/scripts/convert_isaac_vla_v3_to_lerobot.py"


def parse_args() -> argparse.Namespace:
    """解析命令行参数。"""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--old-root", type=Path, default=DEFAULT_OLD_ROOT)
    parser.add_argument("--old-repo-id", default=DEFAULT_OLD_REPO_ID)
    parser.add_argument("--old-expanded-root", type=Path, default=DEFAULT_OLD_EXPANDED_ROOT)
    parser.add_argument("--old-expanded-repo-id", default=DEFAULT_OLD_EXPANDED_REPO_ID)
    parser.add_argument("--isaac-input", type=Path, nargs="+", default=[DEFAULT_ISAAC_INPUT])
    parser.add_argument("--isaac-root", type=Path, default=DEFAULT_ISAAC_ROOT)
    parser.add_argument("--isaac-repo-id", default=DEFAULT_ISAAC_REPO_ID)
    parser.add_argument("--mixed-root", type=Path, default=DEFAULT_MIXED_ROOT)
    parser.add_argument("--mixed-repo-id", default=DEFAULT_MIXED_REPO_ID)
    parser.add_argument("--image-key", default=DEFAULT_IMAGE_KEY)
    parser.add_argument("--dummy-image-size", type=int, nargs=2, metavar=("HEIGHT", "WIDTH"), default=(720, 1280))
    parser.add_argument("--min-duration-sec", type=float, default=1.0)
    parser.add_argument("--video-codec", default="h264")
    parser.add_argument("--video-preset", default="ultrafast")
    parser.add_argument("--video-crf", type=int, default=30)
    parser.add_argument("--video-g", type=int, default=10)
    parser.add_argument("--robot-type", default="miniwalle")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def main() -> None:
    """执行 Experiment 8 数据构建。"""

    args = normalize_paths(parse_args())
    old_meta = LeRobotDatasetMetadata(args.old_repo_id, root=args.old_root)
    isaac_summary = summarize_isaac(args.isaac_input, min_duration_sec=args.min_duration_sec)
    aligned_entries = read_aligned_sampling_entries(args.old_root)
    print_plan(args, old_meta, isaac_summary, aligned_entries)
    if args.dry_run:
        return

    prepare_output_roots(args)
    expand_old_dataset(args, old_meta, aligned_entries)
    convert_isaac_dataset(args)
    aggregate_mixed_dataset(args, aligned_entries)
    print("Experiment 8 dataset build complete.")
    print(f"mixed_root={args.mixed_root}")


def normalize_paths(args: argparse.Namespace) -> argparse.Namespace:
    """把相对路径统一解析到 repo 根目录下。"""

    for name in ("old_root", "old_expanded_root", "isaac_root", "mixed_root"):
        setattr(args, name, repo_path(getattr(args, name)))
    args.isaac_input = [repo_path(path) for path in args.isaac_input]
    return args


def repo_path(path: Path) -> Path:
    """相对路径按 repo 根目录解析，绝对路径保持不变。"""

    return path if path.is_absolute() else REPO_ROOT / path


def summarize_isaac(paths: list[Path], *, min_duration_sec: float) -> dict[str, Any]:
    """读取 Isaac episode 元信息并计算过滤统计。"""

    episodes = load_episodes(discover_episode_dirs(paths))
    kept, skipped = filter_short_episodes(episodes, min_duration_sec=min_duration_sec)
    return {
        "input_episodes": len(episodes),
        "kept_episodes": len(kept),
        "skipped_episodes": [item.__dict__ for item in skipped],
        "input_frames": sum(len(episode.observations) for episode in episodes),
        "kept_frames": sum(len(episode.observations) for episode in kept),
        "min_duration_sec": min_duration_sec,
    }


def print_plan(
    args: argparse.Namespace,
    old_meta: LeRobotDatasetMetadata,
    isaac_summary: dict[str, Any],
    aligned_entries: list[dict[str, Any]],
) -> None:
    """打印构建计划和关键统计。"""

    print("MiniWalle Experiment 8 dataset build")
    print(
        f"old: episodes={old_meta.total_episodes}, frames={old_meta.total_frames}, "
        f"fps={old_meta.fps}, root={args.old_root}"
    )
    print(
        f"isaac: episodes={isaac_summary['input_episodes']} -> {isaac_summary['kept_episodes']}, "
        f"frames={isaac_summary['input_frames']} -> {isaac_summary['kept_frames']}, "
        f"min_duration_sec={isaac_summary['min_duration_sec']}"
    )
    for item in isaac_summary["skipped_episodes"]:
        print(
            f"  skipped {item['episode_id']}: duration_sec={item['duration_sec']:.3f}, "
            f"frames={item['frames']}, task={item['task']}"
        )
    print(f"aligned_sampling_entries={len(aligned_entries)}")
    print(f"old_expanded_root={args.old_expanded_root}")
    print(f"isaac_root={args.isaac_root}")
    print(f"mixed_root={args.mixed_root}")


def prepare_output_roots(args: argparse.Namespace) -> None:
    """准备三个输出目录，必要时整体覆盖。"""

    for path in (args.old_expanded_root, args.isaac_root, args.mixed_root):
        if path.exists() and not args.overwrite:
            raise FileExistsError(f"{path} already exists; pass --overwrite to replace it")
    for path in (args.old_expanded_root, args.isaac_root, args.mixed_root):
        if path.exists():
            shutil.rmtree(path)
        path.parent.mkdir(parents=True, exist_ok=True)


def expand_old_dataset(
    args: argparse.Namespace,
    old_meta: LeRobotDatasetMetadata,
    aligned_entries: list[dict[str, Any]],
) -> None:
    """把 Exp7 旧数据从 13 维扩展成 15 维，并用共享黑色视频补视觉。"""

    validate_old_features(old_meta)
    meta = LeRobotDatasetMetadata.create(
        repo_id=args.old_expanded_repo_id,
        fps=old_meta.fps,
        features=body_chassis_video_features(args.image_key, tuple(args.dummy_image_size)),
        root=args.old_expanded_root,
        robot_type=old_meta.robot_type or args.robot_type,
        use_videos=True,
    )
    transform_old_data_files(args, old_meta)
    write_old_episode_metadata(args, old_meta)
    black_video_path = write_shared_black_video(args, old_meta)
    write_old_dataset_metadata(args, old_meta, meta, black_video_path)
    write_aligned_sampling_metadata(args.old_expanded_root, aligned_entries)
    write_json(
        args.old_expanded_root / "meta/exp8_old_expansion.json",
        old_expansion_metadata(args, old_meta, aligned_entries),
    )
    print(f"expanded old dataset: episodes={old_meta.total_episodes}, frames={old_meta.total_frames}")


def validate_old_features(old_meta: LeRobotDatasetMetadata) -> None:
    """确认旧数据是预期的 13 维 upper-body schema。"""

    expected = list(JOINT_ORDER)
    for key in (OBS_STATE, ACTION):
        feature = old_meta.features.get(key) or {}
        if tuple(feature.get("shape", ())) != (len(expected),) or list(feature.get("names") or []) != expected:
            raise ValueError(f"old dataset {key} must be the 13-dim upper_body_v1 schema")


def body_chassis_video_features(image_key: str, image_size: tuple[int, int]) -> dict[str, dict[str, object]]:
    """构造 15 维 body_chassis_v1 + video 的 LeRobot features。"""

    if not image_key.startswith("observation.images."):
        raise ValueError("--image-key must start with observation.images.")
    schema = MiniWalleSchema(state_profile="body_chassis_v1", action_profile="body_chassis_v1")
    features = schema.lerobot_features()
    height, width = image_size
    features[image_key] = {
        "dtype": "video",
        "shape": (height, width, 3),
        "names": ["height", "width", "channel"],
    }
    return features


def task_index_mapping(meta: LeRobotDatasetMetadata) -> dict[int, str]:
    """把旧 parquet 中的 task_index 还原成任务文本。"""

    return {int(row.task_index): str(task) for task, row in meta.tasks.iterrows()}


def transform_old_data_files(args: argparse.Namespace, old_meta: LeRobotDatasetMetadata) -> None:
    """逐 parquet 文件扩展旧数据的 state/action，不处理任何图像帧。"""

    global_index = 0
    for chunk_index, file_index in old_data_file_pairs(old_meta):
        src_path = args.old_root / DEFAULT_DATA_PATH.format(chunk_index=chunk_index, file_index=file_index)
        dst_path = args.old_expanded_root / DEFAULT_DATA_PATH.format(chunk_index=chunk_index, file_index=file_index)
        df = read_old_data_file(src_path)
        df[OBS_STATE] = [append_chassis_zeros(value) for value in df[OBS_STATE].to_numpy()]
        df[ACTION] = [append_chassis_zeros(value) for value in df[ACTION].to_numpy()]
        df["index"] = np.arange(global_index, global_index + len(df), dtype=np.int64)
        global_index += len(df)
        df = df[[OBS_STATE, ACTION, "timestamp", "frame_index", "episode_index", "index", "task_index"]]
        dst_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(dst_path)
        print(f"expanded_old_data_file={src_path.name} rows={len(df)}")
    if global_index != old_meta.total_frames:
        raise ValueError(f"expanded old frames={global_index}, expected={old_meta.total_frames}")


def old_data_file_pairs(meta: LeRobotDatasetMetadata) -> list[tuple[int, int]]:
    """返回旧数据实际使用的数据 parquet 编号。"""

    return sorted(
        {
            (int(chunk), int(file))
            for chunk, file in zip(
                meta.episodes["data/chunk_index"],
                meta.episodes["data/file_index"],
                strict=False,
            )
        }
    )


def read_old_data_file(path: Path) -> pd.DataFrame:
    """读取旧数据 parquet 中转换需要的列。"""

    return pd.read_parquet(
        path,
        columns=[OBS_STATE, ACTION, "timestamp", "episode_index", "frame_index", "task_index"],
    )


def append_chassis_zeros(vector: Any) -> np.ndarray:
    """在 13 维 upper-body 向量后追加底盘线速度/角速度 0。"""

    values = np.asarray(vector, dtype=np.float32)
    if values.shape != (len(JOINT_ORDER),):
        raise ValueError(f"expected 13-dim old vector, got shape={values.shape}")
    return np.concatenate([values, np.zeros(2, dtype=np.float32)])


def write_old_episode_metadata(args: argparse.Namespace, old_meta: LeRobotDatasetMetadata) -> None:
    """复制旧 episode metadata，并补共享黑色视频的时间区间。"""

    episodes = old_meta.episodes.to_pandas()
    video_prefix = f"videos/{args.image_key}"
    episodes[f"{video_prefix}/chunk_index"] = 0
    episodes[f"{video_prefix}/file_index"] = 0
    episodes[f"{video_prefix}/from_timestamp"] = episodes["dataset_from_index"].astype(float) / old_meta.fps
    episodes[f"{video_prefix}/to_timestamp"] = episodes["dataset_to_index"].astype(float) / old_meta.fps
    path = args.old_expanded_root / DEFAULT_EPISODES_PATH.format(chunk_index=0, file_index=0)
    path.parent.mkdir(parents=True, exist_ok=True)
    episodes.to_parquet(path)


def write_shared_black_video(args: argparse.Namespace, old_meta: LeRobotDatasetMetadata) -> Path:
    """用 ffmpeg 生成一个覆盖全部旧帧的共享 720p 黑色视频。"""

    if args.video_codec != "h264":
        raise ValueError("fast shared black video path currently requires --video-codec h264")
    height, width = args.dummy_image_size
    video_path = args.old_expanded_root / DEFAULT_VIDEO_PATH.format(
        video_key=args.image_key,
        chunk_index=0,
        file_index=0,
    )
    video_path.parent.mkdir(parents=True, exist_ok=True)
    command = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "lavfi",
        "-i",
        f"color=c=black:s={width}x{height}:r={old_meta.fps}",
        "-frames:v",
        str(old_meta.total_frames),
        "-an",
        "-c:v",
        "libx264",
        "-preset",
        args.video_preset,
        "-crf",
        str(args.video_crf),
        "-g",
        str(args.video_g),
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(video_path),
    ]
    print(f"writing_shared_black_video frames={old_meta.total_frames} path={video_path}")
    subprocess.run(command, check=True)
    return video_path


def write_old_dataset_metadata(
    args: argparse.Namespace,
    old_meta: LeRobotDatasetMetadata,
    meta: LeRobotDatasetMetadata,
    black_video_path: Path,
) -> None:
    """写入旧扩展数据集的 info/tasks/stats。"""

    write_tasks(old_meta.tasks, args.old_expanded_root)
    meta.info.total_episodes = old_meta.total_episodes
    meta.info.total_frames = old_meta.total_frames
    meta.info.total_tasks = old_meta.total_tasks
    meta.info.splits = {"train": f"0:{old_meta.total_episodes}"}
    meta.info.features[args.image_key]["info"] = get_video_info(black_video_path)
    write_info(meta.info, args.old_expanded_root)
    write_stats(expand_old_stats(old_meta.stats, image_key=args.image_key, total_frames=old_meta.total_frames), args.old_expanded_root)


def expand_old_stats(
    stats: dict[str, dict[str, np.ndarray]],
    *,
    image_key: str,
    total_frames: int,
) -> dict[str, dict[str, np.ndarray]]:
    """把旧数据统计从 13 维扩成 15 维，并保留黑屏视觉统计。"""

    expanded = {key: {name: np.asarray(value).copy() for name, value in value.items()} for key, value in stats.items()}
    for feature_key in (OBS_STATE, ACTION):
        expanded[feature_key] = expand_vector_stats(expanded[feature_key])
    expanded[image_key] = black_image_stats(total_frames)
    return expanded


def expand_vector_stats(feature_stats: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """在向量类统计后追加两个恒 0 底盘维度。"""

    out: dict[str, np.ndarray] = {}
    for stat_name, value in feature_stats.items():
        if stat_name == "count":
            out[stat_name] = value
            continue
        if value.shape != (len(JOINT_ORDER),):
            raise ValueError(f"old stat {stat_name} shape={value.shape}, expected {(len(JOINT_ORDER),)}")
        out[stat_name] = np.concatenate([value.astype(np.float64), np.zeros(2, dtype=np.float64)])
    return out


def black_image_stats(total_frames: int) -> dict[str, np.ndarray]:
    """返回 720p 黑屏视频的通道统计。"""

    zeros = np.zeros((3, 1, 1), dtype=np.float64)
    return {
        "min": zeros.copy(),
        "max": zeros.copy(),
        "mean": zeros.copy(),
        "std": zeros.copy(),
        "count": np.asarray([total_frames], dtype=np.int64),
        "q01": zeros.copy(),
        "q10": zeros.copy(),
        "q50": zeros.copy(),
        "q90": zeros.copy(),
        "q99": zeros.copy(),
    }


def convert_isaac_dataset(args: argparse.Namespace) -> None:
    """调用 Isaac v3 转换脚本生成真视觉 15 维数据集。"""

    command = [
        sys.executable,
        "-B",
        str(CONVERT_ISAAC_SCRIPT),
        "--output",
        str(args.isaac_root),
        "--repo-id",
        args.isaac_repo_id,
        "--image-key",
        args.image_key,
        "--image-storage",
        "video",
        "--min-duration-sec",
        str(args.min_duration_sec),
        "--video-codec",
        args.video_codec,
        "--video-preset",
        args.video_preset,
        "--video-crf",
        str(args.video_crf),
        "--video-g",
        str(args.video_g),
        "--overwrite",
    ]
    command.extend(["--input", *(str(path) for path in args.isaac_input)])
    subprocess.run(command, check=True)


def aggregate_mixed_dataset(args: argparse.Namespace, aligned_entries: list[dict[str, Any]]) -> None:
    """聚合旧扩展数据和 Isaac 真视觉数据，并重写旧 aligned sampling 侧车。"""

    aggregate_datasets(
        repo_ids=[args.old_expanded_repo_id, args.isaac_repo_id],
        roots=[args.old_expanded_root, args.isaac_root],
        aggr_repo_id=args.mixed_repo_id,
        aggr_root=args.mixed_root,
        video_files_size_in_mb=1,
    )
    write_aligned_sampling_metadata(args.mixed_root, aligned_entries)
    write_json(args.mixed_root / "meta/exp8_mixed_build.json", mixed_build_metadata(args, aligned_entries))


def read_aligned_sampling_entries(root: Path) -> list[dict[str, Any]]:
    """读取旧数据 aligned_sampling.json 中的 episodes 列表。"""

    path = root / "meta/aligned_sampling.json"
    if not path.is_file():
        return []
    payload = json.loads(path.read_text(encoding="utf-8"))
    entries = payload.get("episodes", [])
    if not isinstance(entries, list):
        raise ValueError(f"{path} episodes must be a list")
    return [dict(item) for item in entries]


def old_expansion_metadata(
    args: argparse.Namespace,
    old_meta: LeRobotDatasetMetadata,
    aligned_entries: list[dict[str, Any]],
) -> dict[str, Any]:
    """生成旧数据扩展的可复现 metadata。"""

    return {
        "source_root": str(args.old_root),
        "source_repo_id": args.old_repo_id,
        "repo_id": args.old_expanded_repo_id,
        "canonical_profile": "body_chassis_v1",
        "old_episodes": old_meta.total_episodes,
        "old_frames": old_meta.total_frames,
        "image_key": args.image_key,
        "dummy_image_shape": [*args.dummy_image_size, 3],
        "chassis_append_policy": "zeros",
        "aligned_sampling_entries": len(aligned_entries),
    }


def mixed_build_metadata(args: argparse.Namespace, aligned_entries: list[dict[str, Any]]) -> dict[str, Any]:
    """生成混合数据集的构建 metadata。"""

    return {
        "repo_id": args.mixed_repo_id,
        "source_order": [
            {"repo_id": args.old_expanded_repo_id, "root": str(args.old_expanded_root)},
            {"repo_id": args.isaac_repo_id, "root": str(args.isaac_root)},
        ],
        "canonical_profile": "body_chassis_v1",
        "image_key": args.image_key,
        "min_duration_sec": args.min_duration_sec,
        "old_aligned_sampling_episode_indices_preserved": True,
        "aligned_sampling_entries": len(aligned_entries),
    }


def write_json(path: Path, payload: dict[str, Any]) -> None:
    """写入格式化 JSON。"""

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
