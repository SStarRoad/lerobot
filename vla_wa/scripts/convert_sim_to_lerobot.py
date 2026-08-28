#!/usr/bin/env python
"""Convert MiniWalle frame-motion JSON files into a local LeRobot dataset."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.utils.constants import ACTION, OBS_STATE
from vla_wa.robot_schema import MiniWalleSchema


ActionSource = Literal["current", "next"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert MiniWalle motion_dataset/frames JSON files to LeRobot format."
    )
    parser.add_argument(
        "--input",
        type=Path,
        nargs="+",
        default=Path("/data/kirby/miniwalle-robotics/motion_dataset/frames"),
        help="Input JSON file(s) or directories containing *.json motion episodes.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("vla_wa/data/lerobot_dataset/miniwalle_motion_v1"),
        help="Output dataset root.",
    )
    parser.add_argument(
        "--repo-id",
        default="local/miniwalle_motion_v1",
        help="LeRobot dataset repo_id stored in metadata.",
    )
    parser.add_argument(
        "--robot-type",
        default="miniwalle",
        help="Robot type stored in LeRobot metadata.",
    )
    parser.add_argument(
        "--state-profile",
        choices=("upper_body_v1", "body_chassis_v1"),
        default="upper_body_v1",
        help="MiniWalle observation.state profile.",
    )
    parser.add_argument(
        "--action-profile",
        choices=("upper_body_v1", "body_chassis_v1"),
        default="upper_body_v1",
        help="MiniWalle action profile.",
    )
    parser.add_argument(
        "--action-source",
        choices=("current", "next"),
        default="current",
        help="Use current-frame or next-frame target_state as the per-frame action.",
    )
    parser.add_argument(
        "--fps",
        type=int,
        default=None,
        help="Override dataset fps. By default, uses the first motion file's fps.",
    )
    parser.add_argument(
        "--task-template",
        default="{instruction}",
        help="Task text template. Available fields: motion_id, instruction, style, intensity, tempo.",
    )
    parser.add_argument(
        "--style-task-overrides",
        nargs="*",
        default=[],
        metavar="STYLE=TASK",
        help="Override task text for motions with matching style, e.g. normalized_pose_video=跳舞.",
    )
    parser.add_argument(
        "--dummy-image-key",
        default=None,
        help=(
            "Optional image feature key to add as a black dummy camera, e.g. "
            "observation.images.context. SmolVLA model forward currently expects at least one image."
        ),
    )
    parser.add_argument(
        "--image-root",
        type=Path,
        default=None,
        help=(
            "Directory containing Isaac RGB episode sidecars named <motion_id>.json. "
            "Each sidecar points to per-frame JPG/PNG images."
        ),
    )
    parser.add_argument(
        "--image-key",
        default=None,
        help=(
            "Override the image feature key from sidecars, e.g. observation.images.context. "
            "Defaults to the sidecar camera_key."
        ),
    )
    parser.add_argument(
        "--dummy-image-size",
        type=int,
        nargs=2,
        metavar=("HEIGHT", "WIDTH"),
        default=(64, 64),
        help="Dummy image size as HEIGHT WIDTH.",
    )
    parser.add_argument(
        "--image-storage",
        choices=("image", "video"),
        default="image",
        help="Store visual features as embedded images or encoded videos.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Delete an existing output directory before writing.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate inputs and print the planned conversion without writing a dataset.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.dummy_image_key and args.image_root:
        raise ValueError("--dummy-image-key and --image-root are mutually exclusive")
    input_files = discover_input_files(args.input)
    motions = [load_motion(path) for path in input_files]
    if not motions:
        raise ValueError(f"no motion JSON files found under {args.input}")

    style_task_overrides = parse_style_task_overrides(args.style_task_overrides)
    fps = args.fps or infer_dataset_fps(motions)
    schema = MiniWalleSchema(state_profile=args.state_profile, action_profile=args.action_profile)
    features = schema.lerobot_features()
    image_sidecars = load_image_sidecars(args.image_root, motions, image_key=args.image_key, expected_fps=fps)
    if args.dummy_image_key:
        add_dummy_image_feature(
            features,
            args.dummy_image_key,
            tuple(args.dummy_image_size),
            storage=args.image_storage,
        )
    if image_sidecars:
        image_key, image_size = infer_image_feature(image_sidecars)
        add_image_feature(features, image_key, image_size, storage=args.image_storage)

    print(
        f"Converting {len(motions)} episode(s): fps={fps}, "
        f"state_dim={schema.state_dim}, action_dim={schema.action_dim}"
    )
    if args.dummy_image_key or image_sidecars:
        print(f"Visual storage: {args.image_storage}")
    if image_sidecars:
        print(f"Using real image feature: key={image_key}, size={image_size[0]}x{image_size[1]}")
    print(f"Output: {args.output}")
    if args.dry_run:
        for motion in motions:
            print_episode_summary(motion, args.task_template, style_task_overrides)
        return

    prepare_output_dir(args.output, overwrite=args.overwrite)
    dataset = LeRobotDataset.create(
        repo_id=args.repo_id,
        fps=fps,
        features=features,
        root=args.output,
        robot_type=args.robot_type,
        use_videos=args.image_storage == "video",
    )

    aligned_entries: list[dict[str, Any]] = []
    try:
        for motion in motions:
            episode_index = dataset.meta.total_episodes
            add_motion_episode(
                dataset,
                motion,
                schema=schema,
                task_template=args.task_template,
                style_task_overrides=style_task_overrides,
                action_source=args.action_source,
                dummy_image_key=args.dummy_image_key,
                dummy_image_size=tuple(args.dummy_image_size),
                image_sidecar=image_sidecars.get(motion_id_for(motion)),
            )
            dataset.save_episode()
            aligned_entry = build_aligned_sampling_entry(
                motion,
                episode_index=episode_index,
                task=format_task(motion, args.task_template, style_task_overrides=style_task_overrides),
            )
            if aligned_entry is not None:
                aligned_entries.append(aligned_entry)
        dataset.finalize()
        write_aligned_sampling_metadata(args.output, aligned_entries)
    except Exception:
        dataset.clear_episode_buffer(delete_images=True)
        raise

    print(f"Wrote {dataset.meta.total_episodes} episode(s), {dataset.meta.total_frames} frame(s).")
    if aligned_entries:
        print(f"Wrote aligned sampling metadata for {len(aligned_entries)} episode(s).")


def discover_input_files(paths: Path | list[Path]) -> list[Path]:
    if isinstance(paths, Path):
        paths = [paths]

    files: list[Path] = []
    seen: set[Path] = set()
    for path in paths:
        if path.is_file():
            candidates = [path]
        else:
            if not path.exists():
                raise FileNotFoundError(path)
            candidates = sorted(path.glob("*.json"))
        for candidate in candidates:
            if candidate.name.endswith("_summary.json"):
                continue
            resolved = candidate.resolve()
            if resolved not in seen:
                files.append(candidate)
                seen.add(resolved)
    return files


def parse_style_task_overrides(values: list[str]) -> dict[str, str]:
    overrides: dict[str, str] = {}
    for value in values:
        if "=" not in value:
            raise ValueError(f"--style-task-overrides entries must be STYLE=TASK, got: {value}")
        style, task = value.split("=", 1)
        style = style.strip()
        task = task.strip()
        if not style or not task:
            raise ValueError(f"--style-task-overrides entries must include non-empty STYLE and TASK: {value}")
        overrides[style] = task
    return overrides


def load_motion(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        motion = json.load(f)
    motion["_source_path"] = str(path)
    validate_motion(motion)
    return motion


def validate_motion(motion: dict[str, Any]) -> None:
    frames = motion.get("frames")
    if not isinstance(frames, list) or not frames:
        raise ValueError(f"{motion.get('_source_path', '<memory>')} must contain non-empty frames")
    for index, frame in enumerate(frames):
        if not isinstance(frame, dict):
            raise ValueError(f"frames[{index}] must be an object")
        if "joints" not in frame or not isinstance(frame["joints"], dict):
            raise ValueError(f"frames[{index}].joints must be an object")
        if "t" not in frame:
            raise ValueError(f"frames[{index}].t is required")


def infer_dataset_fps(motions: list[dict[str, Any]]) -> int:
    fps_values = {int(motion.get("fps")) for motion in motions if motion.get("fps") is not None}
    if not fps_values:
        raise ValueError("no fps found in input motions; pass --fps")
    if len(fps_values) > 1:
        raise ValueError(f"mixed fps values are not supported in one LeRobot dataset: {sorted(fps_values)}")
    return fps_values.pop()


def prepare_output_dir(path: Path, *, overwrite: bool) -> None:
    if path.exists():
        if not overwrite:
            raise FileExistsError(f"{path} already exists; pass --overwrite to replace it")
        shutil.rmtree(path)
    path.parent.mkdir(parents=True, exist_ok=True)


def add_motion_episode(
    dataset: LeRobotDataset,
    motion: dict[str, Any],
    *,
    schema: MiniWalleSchema,
    task_template: str,
    style_task_overrides: dict[str, str],
    action_source: ActionSource,
    dummy_image_key: str | None = None,
    dummy_image_size: tuple[int, int] = (64, 64),
    image_sidecar: dict[str, Any] | None = None,
) -> None:
    frames = motion["frames"]
    task = format_task(motion, task_template, style_task_overrides=style_task_overrides)
    dummy_image = make_dummy_image(dummy_image_size) if dummy_image_key else None
    image_frames = image_sidecar["frames"] if image_sidecar else None
    image_key = image_sidecar["camera_key"] if image_sidecar else None
    for index, frame in enumerate(frames):
        state = schema.vectorize_state(frame["joints"])
        action_frame = select_action_frame(frames, index, action_source)
        action = schema.vectorize_action(action_frame["joints"])
        out_frame = {
            OBS_STATE: np.asarray(state, dtype=np.float32),
            ACTION: np.asarray(action, dtype=np.float32),
            "task": task,
        }
        if dummy_image_key and dummy_image is not None:
            out_frame[dummy_image_key] = dummy_image
        if image_frames is not None and image_key is not None:
            out_frame[image_key] = load_rgb_image(image_frames[index]["image_path"])
        dataset.add_frame(out_frame)


def add_dummy_image_feature(
    features: dict[str, dict[str, object]],
    key: str,
    size: tuple[int, int],
    *,
    storage: str = "image",
) -> None:
    add_image_feature(features, key, size, storage=storage)


def add_image_feature(
    features: dict[str, dict[str, object]],
    key: str,
    size: tuple[int, int],
    *,
    storage: str = "image",
) -> None:
    if not key.startswith("observation.images."):
        raise ValueError("image feature key must start with observation.images.")
    if storage not in {"image", "video"}:
        raise ValueError(f"unsupported image storage: {storage}")
    height, width = size
    features[key] = {
        "dtype": storage,
        "shape": (height, width, 3),
        "names": ["height", "width", "channel"],
    }


def make_dummy_image(size: tuple[int, int]) -> np.ndarray:
    height, width = size
    return np.zeros((height, width, 3), dtype=np.uint8)


def load_image_sidecars(
    image_root: Path | None,
    motions: list[dict[str, Any]],
    *,
    image_key: str | None,
    expected_fps: int,
) -> dict[str, dict[str, Any]]:
    if image_root is None:
        return {}
    if not image_root.exists():
        raise FileNotFoundError(image_root)
    sidecars: dict[str, dict[str, Any]] = {}
    for motion in motions:
        motion_id = motion_id_for(motion)
        sidecar_path = image_root / f"{motion_id}.json"
        if not sidecar_path.is_file():
            raise FileNotFoundError(f"missing image sidecar for {motion_id}: {sidecar_path}")
        sidecar = load_image_sidecar(sidecar_path, image_key=image_key)
        validate_image_sidecar(sidecar, motion=motion, expected_fps=expected_fps)
        sidecars[motion_id] = sidecar
    return sidecars


def load_image_sidecar(path: Path, *, image_key: str | None) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        payload = json.load(f)
    raw_image_size = payload.get("image_size") or {}
    raw_frames = payload.get("frames")
    if not isinstance(raw_frames, list) or not raw_frames:
        raise ValueError(f"{path} must contain non-empty frames")
    camera_key = image_key or str(payload.get("camera_key") or "")
    sidecar = {
        "path": path,
        "motion_id": str(payload.get("motion_id") or path.stem),
        "fps": int(payload.get("fps") or 0),
        "camera_key": camera_key,
        "image_size": (int(raw_image_size.get("height") or 0), int(raw_image_size.get("width") or 0)),
        "frames": [],
    }
    for expected_index, raw_frame in enumerate(raw_frames):
        if not isinstance(raw_frame, dict):
            raise ValueError(f"{path} frames[{expected_index}] must be an object")
        frame_index = int(raw_frame.get("frame_index", expected_index))
        image_path = Path(str(raw_frame.get("image_path") or ""))
        if not image_path.is_absolute():
            image_path = (path.parent / image_path).resolve()
        sidecar["frames"].append({"frame_index": frame_index, "image_path": image_path})
    return sidecar


def validate_image_sidecar(sidecar: dict[str, Any], *, motion: dict[str, Any], expected_fps: int) -> None:
    motion_id = motion_id_for(motion)
    if sidecar["motion_id"] != motion_id:
        raise ValueError(f"{sidecar['path']} motion_id={sidecar['motion_id']!r}, expected {motion_id!r}")
    if sidecar["fps"] != int(expected_fps):
        raise ValueError(f"{motion_id} sidecar fps={sidecar['fps']}, expected dataset fps={expected_fps}")
    if not str(sidecar["camera_key"]).startswith("observation.images."):
        raise ValueError(f"{motion_id} camera_key must start with observation.images.")
    if sidecar["image_size"][0] <= 0 or sidecar["image_size"][1] <= 0:
        raise ValueError(f"{motion_id} image_size must be positive")
    frames = motion["frames"]
    image_frames = sidecar["frames"]
    if len(image_frames) != len(frames):
        raise ValueError(f"{motion_id} has {len(image_frames)} image frames, expected {len(frames)}")
    for expected_index, image_frame in enumerate(image_frames):
        if int(image_frame["frame_index"]) != expected_index:
            raise ValueError(f"{motion_id} image frame index {image_frame['frame_index']}, expected {expected_index}")
        if not Path(image_frame["image_path"]).is_file():
            raise FileNotFoundError(image_frame["image_path"])


def infer_image_feature(sidecars: dict[str, dict[str, Any]]) -> tuple[str, tuple[int, int]]:
    keys = {str(sidecar["camera_key"]) for sidecar in sidecars.values()}
    sizes = {tuple(sidecar["image_size"]) for sidecar in sidecars.values()}
    if len(keys) != 1:
        raise ValueError(f"mixed image camera keys are not supported: {sorted(keys)}")
    if len(sizes) != 1:
        raise ValueError(f"mixed image sizes are not supported: {sorted(sizes)}")
    return keys.pop(), sizes.pop()


def load_rgb_image(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        return np.asarray(image.convert("RGB"), dtype=np.uint8)


def motion_id_for(motion: dict[str, Any]) -> str:
    return str(motion.get("motion_id") or Path(motion.get("_source_path", "motion")).stem)


def select_action_frame(frames: list[dict[str, Any]], index: int, action_source: ActionSource) -> dict[str, Any]:
    if action_source == "current":
        return frames[index]
    if action_source == "next":
        return frames[min(index + 1, len(frames) - 1)]
    raise ValueError(f"unsupported action source: {action_source}")


def format_task(
    motion: dict[str, Any],
    template: str,
    *,
    style_task_overrides: dict[str, str] | None = None,
) -> str:
    style = motion.get("style") or ""
    if style_task_overrides and style in style_task_overrides:
        return style_task_overrides[style]
    values = {
        "motion_id": motion.get("motion_id") or Path(motion.get("_source_path", "motion")).stem,
        "instruction": motion.get("instruction") or motion.get("motion_id") or "MiniWalle motion",
        "style": style,
        "intensity": motion.get("intensity") if motion.get("intensity") is not None else "",
        "tempo": motion.get("tempo") if motion.get("tempo") is not None else "",
    }
    return template.format(**values).strip()


def build_aligned_sampling_entry(motion: dict[str, Any], *, episode_index: int, task: str) -> dict[str, Any] | None:
    meta = motion.get("meta")
    if not isinstance(meta, dict) or meta.get("episode_type") != "instruction_aligned_episode":
        return None
    alignment = meta.get("alignment")
    if not isinstance(alignment, dict):
        raise ValueError(f"{motion.get('_source_path', '<memory>')} is missing meta.alignment")
    ranges = normalize_frame_ranges(alignment.get("allowed_obs_start_frame_ranges"))
    if not ranges:
        raise ValueError(f"{motion.get('_source_path', '<memory>')} has no allowed obs start ranges")
    return {
        "episode_index": int(episode_index),
        "motion_id": motion.get("motion_id") or Path(motion.get("_source_path", "motion")).stem,
        "task": task,
        "episode_type": "instruction_aligned_episode",
        "motion_start_frame": int(alignment.get("motion_start_frame", -1)),
        "motion_end_frame": int(alignment.get("motion_end_frame", -1)),
        "allowed_obs_start_frame_ranges": ranges,
        "semantic_index": int(alignment.get("semantic_index", -1)),
        "paraphrase_index": int(alignment.get("paraphrase_index", -1)),
        "task_type": str(meta.get("task_type") or ""),
        "semantic_name": str(meta.get("semantic_name") or ""),
        "semantic_confidence": str(meta.get("semantic_confidence") or ""),
        "terminal_policy": str(meta.get("terminal_policy") or ""),
        "target_reached_frame": int(alignment.get("target_reached_frame", -1)),
        "hold_start_frame": int(alignment.get("hold_start_frame", -1)),
        "hold_end_frame": int(alignment.get("hold_end_frame", -1)),
        "base_episode_index": int(alignment.get("base_episode_index", -1)),
        "text_index": int(alignment.get("text_index", -1)),
        "warmup_variant_index": int(alignment.get("warmup_variant_index", -1)),
    }


def normalize_frame_ranges(value: Any) -> list[list[int]]:
    if not isinstance(value, list):
        return []
    ranges: list[list[int]] = []
    for item in value:
        if not isinstance(item, (list, tuple)) or len(item) != 2:
            continue
        start, end = int(item[0]), int(item[1])
        if start > end:
            start, end = end, start
        ranges.append([start, end])
    return ranges


def write_aligned_sampling_metadata(output_root: Path, entries: list[dict[str, Any]]) -> None:
    meta_dir = output_root / "meta"
    meta_dir.mkdir(parents=True, exist_ok=True)
    sidecar_path = meta_dir / "aligned_sampling.json"
    payload = {
        "version": "v1",
        "description": "Valid observation start frames for instruction_aligned_episode training samples.",
        "episodes": entries,
    }
    sidecar_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    patch_episode_metadata_columns(output_root, entries)


def patch_episode_metadata_columns(output_root: Path, entries: list[dict[str, Any]]) -> None:
    episodes_dir = output_root / "meta" / "episodes"
    paths = sorted(episodes_dir.glob("*/*.parquet"))
    if not paths:
        return
    by_episode = {int(entry["episode_index"]): entry for entry in entries}
    for path in paths:
        df = pd.read_parquet(path)
        df["episode_type"] = ""
        df["alignment_motion_start_frame"] = -1
        df["alignment_motion_end_frame"] = -1
        df["alignment_allowed_obs_start_frame_ranges_json"] = "[]"
        df["alignment_semantic_index"] = -1
        df["alignment_paraphrase_index"] = -1
        df["alignment_task_type"] = ""
        df["alignment_semantic_name"] = ""
        df["alignment_semantic_confidence"] = ""
        df["alignment_terminal_policy"] = ""
        df["alignment_target_reached_frame"] = -1
        df["alignment_hold_start_frame"] = -1
        df["alignment_hold_end_frame"] = -1
        df["alignment_base_episode_index"] = -1
        df["alignment_text_index"] = -1
        df["alignment_warmup_variant_index"] = -1
        for row_index, episode_index in df["episode_index"].items():
            entry = by_episode.get(int(episode_index))
            if entry is None:
                continue
            df.at[row_index, "episode_type"] = entry["episode_type"]
            df.at[row_index, "alignment_motion_start_frame"] = entry["motion_start_frame"]
            df.at[row_index, "alignment_motion_end_frame"] = entry["motion_end_frame"]
            df.at[row_index, "alignment_allowed_obs_start_frame_ranges_json"] = json.dumps(
                entry["allowed_obs_start_frame_ranges"],
                ensure_ascii=False,
            )
            df.at[row_index, "alignment_semantic_index"] = entry["semantic_index"]
            df.at[row_index, "alignment_paraphrase_index"] = entry["paraphrase_index"]
            df.at[row_index, "alignment_task_type"] = entry.get("task_type", "")
            df.at[row_index, "alignment_semantic_name"] = entry.get("semantic_name", "")
            df.at[row_index, "alignment_semantic_confidence"] = entry.get("semantic_confidence", "")
            df.at[row_index, "alignment_terminal_policy"] = entry.get("terminal_policy", "")
            df.at[row_index, "alignment_target_reached_frame"] = entry.get("target_reached_frame", -1)
            df.at[row_index, "alignment_hold_start_frame"] = entry.get("hold_start_frame", -1)
            df.at[row_index, "alignment_hold_end_frame"] = entry.get("hold_end_frame", -1)
            df.at[row_index, "alignment_base_episode_index"] = entry.get("base_episode_index", -1)
            df.at[row_index, "alignment_text_index"] = entry.get("text_index", -1)
            df.at[row_index, "alignment_warmup_variant_index"] = entry.get("warmup_variant_index", -1)
        df.to_parquet(path)


def print_episode_summary(
    motion: dict[str, Any],
    task_template: str,
    style_task_overrides: dict[str, str] | None = None,
) -> None:
    source = motion.get("_source_path", "<memory>")
    frames = motion["frames"]
    print(
        f"- {source}: motion_id={motion.get('motion_id')}, fps={motion.get('fps')}, "
        f"frames={len(frames)}, task={format_task(motion, task_template, style_task_overrides=style_task_overrides)!r}"
    )


if __name__ == "__main__":
    main()
