#!/usr/bin/env python
"""将 MiniWalle Isaac VLA v3 episode 转换为 LeRobot 数据集。

输入 episode 目录必须包含三份文件：
- episode.json
- observation.jsonl
- robot.mp4

转换以 observation 的 action_fps 为 LeRobot dataset fps。每条 observation
写成一帧 LeRobot 样本，action 映射到 body_chassis_v1 的 15 维 canonical
命令空间，图像按 timestamp_ms 从 robot.mp4 抽取，observation.state
默认使用上一条 canonical action，首帧使用 neutral pose + 底盘 0。
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
for import_root in (REPO_ROOT / "src", REPO_ROOT):
    if str(import_root) not in sys.path:
        sys.path.insert(0, str(import_root))

from lerobot.configs import VideoEncoderConfig  # noqa: E402
from lerobot.datasets.lerobot_dataset import LeRobotDataset  # noqa: E402
from lerobot.utils.constants import ACTION, OBS_STATE  # noqa: E402
from vla_wa.robot_schema.miniwalle_schema import (  # noqa: E402
    CHASSIS_LIMITS,
    JOINT_SPEC_BY_NAME,
    MiniWalleSchema,
)


SCHEMA_VERSION = "miniwalle.isaac.vla_tasks_v3.episode.v1"
DEFAULT_INPUT = Path("/data/kirby/miniwalle-robotics/data/isaac_vla_v3/episodes")
DEFAULT_OUTPUT = REPO_ROOT / "vla_wa/data/lerobot_dataset/miniwalle_isaac_vla_v3_body_chassis_v1"
DEFAULT_REPO_ID = "local/miniwalle_isaac_vla_v3_body_chassis_v1"
DEFAULT_IMAGE_KEY = "observation.images.context"
DEFAULT_OUTPUT_IMAGE_SIZE = (288, 512)
CANONICAL_PROFILE = "body_chassis_v1"
SOURCE_ACTION_CHANNELS = (
    "base_linear_mps",
    "base_angular_degps",
    "head_pitch_abs_deg",
    "head_yaw_abs_deg",
)

FrameOobMode = Literal["error", "clamp", "drop"]
StateMode = Literal["previous_action", "neutral"]
NeutralPreset = Literal["hardware_default", "omni_neutral"]
ImageStorage = Literal["image", "video"]


@dataclass(frozen=True)
class EpisodeMeta:
    """episode.json 中与转换有关的元数据。"""

    episode_id: str
    scene_id: str
    instruction: str
    video_file: str
    video_fps: float
    action_fps: float
    action_channels: tuple[str, ...]
    action_units: tuple[str, ...]


@dataclass(frozen=True)
class Observation:
    """observation.jsonl 中的一条动作记录。"""

    index: int
    timestamp_ms: int
    action: np.ndarray


@dataclass(frozen=True)
class Episode:
    """一个已校验的 Isaac VLA v3 episode。"""

    path: Path
    meta: EpisodeMeta
    observations: tuple[Observation, ...]

    @property
    def video_path(self) -> Path:
        """返回 robot.mp4 的实际路径。"""

        return self.path / self.meta.video_file

    @property
    def duration_sec(self) -> float:
        """按最后一条 observation.timestamp_ms 计算 episode 时长。"""

        return self.observations[-1].timestamp_ms / 1000.0


@dataclass(frozen=True)
class VideoInfo:
    """视频的基础几何信息。"""

    width: int
    height: int
    fps: float
    frame_count: int


@dataclass(frozen=True)
class DatasetSpec:
    """LeRobot 输出数据集的固定规格。"""

    fps: int
    image_shape: tuple[int, int, int]
    action_names: tuple[str, ...]
    action_units: tuple[str, ...]
    state_names: tuple[str, ...]


@dataclass(frozen=True)
class EpisodeWriteSummary:
    """单个 episode 写入结果。"""

    episode_id: str
    source_path: str
    task: str
    frames: int
    dropped_frames: int
    clamped_frames: int


@dataclass(frozen=True)
class SkippedEpisode:
    """被过滤掉的 episode 摘要。"""

    episode_id: str
    source_path: str
    task: str
    frames: int
    duration_sec: float
    reason: str


class VideoFrameReader:
    """按帧号从单个 robot.mp4 读取 RGB 图像。"""

    def __init__(self, path: Path, *, output_size: tuple[int, int]):
        """打开视频并读取基础信息。"""

        self.path = path
        self.output_size = output_size
        self.capture = cv2.VideoCapture(str(path))
        if not self.capture.isOpened():
            raise ValueError(f"cannot open video: {path}")
        self.info = probe_open_capture(self.capture, path)

    def read_rgb(self, frame_index: int) -> np.ndarray:
        """读取指定帧并转成 RGB uint8。"""

        self.capture.set(cv2.CAP_PROP_POS_FRAMES, int(frame_index))
        ok, frame = self.capture.read()
        if not ok or frame is None:
            raise ValueError(f"cannot read frame {frame_index} from {self.path}")
        frame = resize_bgr(frame, self.output_size)
        return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    def close(self) -> None:
        """释放视频句柄。"""

        self.capture.release()


def parse_args() -> argparse.Namespace:
    """解析命令行参数。"""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, nargs="+", default=[DEFAULT_INPUT])
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--repo-id", default=DEFAULT_REPO_ID)
    parser.add_argument("--robot-type", default="miniwalle")
    parser.add_argument("--image-key", default=DEFAULT_IMAGE_KEY)
    parser.add_argument(
        "--output-image-size",
        type=int,
        nargs=2,
        metavar=("HEIGHT", "WIDTH"),
        default=DEFAULT_OUTPUT_IMAGE_SIZE,
        help="Resize extracted RGB frames to HEIGHT WIDTH before writing the LeRobot dataset.",
    )
    parser.add_argument("--image-storage", choices=("image", "video"), default="video")
    parser.add_argument("--video-codec", default="h264", help="LeRobot video encoder codec.")
    parser.add_argument("--video-preset", default="ultrafast", help="Video encoder preset.")
    parser.add_argument("--video-crf", type=float, default=30, help="Video encoder CRF/quality value.")
    parser.add_argument("--video-g", type=int, default=10, help="Video keyframe interval.")
    parser.add_argument(
        "--streaming-encoding",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="For video storage, stream frames directly to the encoder instead of writing temporary PNGs.",
    )
    parser.add_argument(
        "--encoder-threads",
        type=int,
        default=2,
        help="Global encoder thread count passed to LeRobot video encoding.",
    )
    parser.add_argument(
        "--encoder-queue-maxsize",
        type=int,
        default=0,
        help="Streaming encoder queue size. 0 means unbounded, useful for offline conversion.",
    )
    parser.add_argument(
        "--video-files-size-mb",
        type=int,
        default=None,
        help="Optional target max size for LeRobot video chunk files.",
    )
    parser.add_argument("--state-mode", choices=("previous_action", "neutral"), default="previous_action")
    parser.add_argument("--neutral-preset", choices=("hardware_default", "omni_neutral"), default="hardware_default")
    parser.add_argument("--frame-oob", choices=("error", "clamp", "drop"), default="clamp")
    parser.add_argument(
        "--min-duration-sec",
        type=float,
        default=0.0,
        help="Skip episodes whose last observation.timestamp_ms is shorter than this threshold.",
    )
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def main() -> None:
    """执行完整转换流程。"""

    args = normalize_args(parse_args())
    episodes, skipped_episodes = filter_short_episodes(
        load_episodes(discover_episode_dirs(args.input)),
        min_duration_sec=args.min_duration_sec,
    )
    if not episodes:
        raise ValueError(f"all episodes were skipped by --min-duration-sec={args.min_duration_sec}")
    schema = MiniWalleSchema(state_profile=CANONICAL_PROFILE, action_profile=CANONICAL_PROFILE)
    spec = infer_dataset_spec(episodes, schema=schema, output_image_size=args.output_image_size)
    features = build_lerobot_features(spec, image_key=args.image_key, image_storage=args.image_storage)
    print_plan(args, episodes, skipped_episodes, spec)
    if args.dry_run:
        return

    prepare_output(args.output, overwrite=args.overwrite)
    dataset = LeRobotDataset.create(
        repo_id=args.repo_id,
        fps=spec.fps,
        features=features,
        root=args.output,
        robot_type=args.robot_type,
        use_videos=args.image_storage == "video",
        camera_encoder=build_camera_encoder(args),
        streaming_encoding=args.image_storage == "video" and args.streaming_encoding,
        encoder_threads=args.encoder_threads,
        encoder_queue_maxsize=args.encoder_queue_maxsize,
        video_files_size_in_mb=args.video_files_size_mb,
    )
    summaries = write_dataset(dataset, episodes, args, spec, schema)
    write_conversion_metadata(args.output, args, spec, summaries, skipped_episodes)
    print(f"Wrote {dataset.meta.total_episodes} episode(s), {dataset.meta.total_frames} frame(s).")


def normalize_args(args: argparse.Namespace) -> argparse.Namespace:
    """校验并规范化命令行参数。"""

    height, width = (int(value) for value in args.output_image_size)
    if height <= 0 or width <= 0:
        raise ValueError(f"--output-image-size must be positive, got {(height, width)}")
    if args.image_storage == "video" and (height % 2 != 0 or width % 2 != 0):
        raise ValueError("video output image height and width must be even for yuv420p encoders")
    args.output_image_size = (height, width)

    if args.encoder_threads is not None and args.encoder_threads <= 0:
        raise ValueError(f"--encoder-threads must be positive, got {args.encoder_threads}")
    if args.encoder_queue_maxsize < 0:
        raise ValueError(f"--encoder-queue-maxsize must be non-negative, got {args.encoder_queue_maxsize}")
    if args.video_files_size_mb is not None and args.video_files_size_mb <= 0:
        raise ValueError(f"--video-files-size-mb must be positive, got {args.video_files_size_mb}")
    return args


def build_camera_encoder(args: argparse.Namespace) -> VideoEncoderConfig | None:
    """按可选参数构造视频编码器；未指定时保持 LeRobot 默认行为。"""

    if args.image_storage != "video":
        return None
    if args.video_codec is None and args.video_preset is None and args.video_crf is None and args.video_g is None:
        return None

    kwargs: dict[str, object] = {}
    if args.video_codec is not None:
        kwargs["vcodec"] = args.video_codec
    if args.video_preset is not None:
        kwargs["preset"] = args.video_preset
    if args.video_crf is not None:
        kwargs["crf"] = args.video_crf
    if args.video_g is not None:
        kwargs["g"] = args.video_g
    return VideoEncoderConfig(**kwargs)


def discover_episode_dirs(paths: list[Path]) -> list[Path]:
    """从输入路径发现 episode 目录。"""

    episode_dirs: list[Path] = []
    for path in paths:
        episode_dirs.extend(episode_dirs_for_path(path))
    unique = {path.resolve(): path for path in episode_dirs}
    if not unique:
        raise ValueError(f"no episode directories found under: {paths}")
    return [unique[key] for key in sorted(unique)]


def episode_dirs_for_path(path: Path) -> list[Path]:
    """解析单个输入路径对应的 episode 目录列表。"""

    if not path.exists():
        raise FileNotFoundError(path)
    if (path / "episode.json").is_file():
        return [path]
    return sorted(child for child in path.iterdir() if (child / "episode.json").is_file())


def load_episodes(paths: list[Path]) -> list[Episode]:
    """读取并校验多个 episode。"""

    episodes = [load_episode(path) for path in paths]
    if not episodes:
        raise ValueError("no valid episodes loaded")
    return episodes


def load_episode(path: Path) -> Episode:
    """读取一个 episode 的 meta 和 observations。"""

    meta = load_episode_meta(path / "episode.json")
    validate_source_action_channels(path, meta.action_channels)
    observations = tuple(load_observations(path / "observation.jsonl", action_dim=len(meta.action_channels)))
    require_file(path / meta.video_file)
    if not observations:
        raise ValueError(f"{path} has no observations")
    validate_observation_order(path, observations)
    return Episode(path=path, meta=meta, observations=observations)


def filter_short_episodes(
    episodes: list[Episode],
    *,
    min_duration_sec: float,
) -> tuple[list[Episode], list[SkippedEpisode]]:
    """按最短时长过滤 episode，返回保留列表和跳过摘要。"""

    if min_duration_sec < 0:
        raise ValueError(f"--min-duration-sec must be non-negative, got {min_duration_sec}")
    if min_duration_sec <= 0:
        return episodes, []

    kept: list[Episode] = []
    skipped: list[SkippedEpisode] = []
    for episode in episodes:
        if episode.duration_sec >= min_duration_sec:
            kept.append(episode)
            continue
        skipped.append(
            SkippedEpisode(
                episode_id=episode.meta.episode_id,
                source_path=str(episode.path),
                task=episode.meta.instruction,
                frames=len(episode.observations),
                duration_sec=episode.duration_sec,
                reason=f"duration_sec < {min_duration_sec}",
            )
        )
    return kept, skipped


def validate_source_action_channels(path: Path, channels: tuple[str, ...]) -> None:
    """确认 Isaac v3 原始 action 通道可无歧义映射。"""

    if channels != SOURCE_ACTION_CHANNELS:
        raise ValueError(f"{path}: action_channels must be {SOURCE_ACTION_CHANNELS}, got {channels}")


def load_episode_meta(path: Path) -> EpisodeMeta:
    """读取 episode.json。"""

    payload = read_json(path)
    meta = require_dict(payload.get("meta"), f"{path}:meta")
    schema_version = str(meta.get("schema_version", SCHEMA_VERSION))
    if schema_version != SCHEMA_VERSION:
        raise ValueError(f"{path}: unsupported schema_version {schema_version!r}")
    channels = tuple(require_str_list(meta.get("action_channels"), f"{path}:action_channels"))
    units = tuple(str(item) for item in meta.get("action_units", []))
    if len(units) != len(channels):
        raise ValueError(f"{path}: action_units length must match action_channels")
    return EpisodeMeta(
        episode_id=require_str(meta.get("episode_id"), f"{path}:episode_id"),
        scene_id=require_str(meta.get("scene_id"), f"{path}:scene_id"),
        instruction=require_str(meta.get("language_instruction"), f"{path}:language_instruction"),
        video_file=require_str(meta.get("video_file"), f"{path}:video_file"),
        video_fps=require_positive_float(meta.get("video_fps"), f"{path}:video_fps"),
        action_fps=require_positive_float(meta.get("action_fps"), f"{path}:action_fps"),
        action_channels=channels,
        action_units=units,
    )


def load_observations(path: Path, *, action_dim: int) -> list[Observation]:
    """读取 observation.jsonl。"""

    require_file(path)
    observations: list[Observation] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            observations.append(parse_observation(path, line_number, line, action_dim=action_dim))
    return observations


def parse_observation(path: Path, line_number: int, line: str, *, action_dim: int) -> Observation:
    """解析 observation.jsonl 的单行 JSON。"""

    try:
        payload = json.loads(line)
    except json.JSONDecodeError as exc:
        raise ValueError(f"{path}:{line_number}: invalid json") from exc
    action = np.asarray(require_number_list(payload.get("action"), f"{path}:{line_number}:action"), dtype=np.float32)
    if action.shape != (action_dim,):
        raise ValueError(f"{path}:{line_number}: action dim {action.shape[0]}, expected {action_dim}")
    return Observation(
        index=require_non_negative_int(payload.get("index"), f"{path}:{line_number}:index"),
        timestamp_ms=require_non_negative_int(payload.get("timestamp_ms"), f"{path}:{line_number}:timestamp_ms"),
        action=action,
    )


def validate_observation_order(path: Path, observations: tuple[Observation, ...]) -> None:
    """校验 observation 的 index 和 timestamp 单调。"""

    previous_index = -1
    previous_timestamp = -1
    for item in observations:
        if item.index <= previous_index:
            raise ValueError(f"{path}: observation index must be strictly increasing")
        if item.timestamp_ms < previous_timestamp:
            raise ValueError(f"{path}: observation timestamp_ms must be monotonic")
        previous_index = item.index
        previous_timestamp = item.timestamp_ms


def infer_dataset_spec(
    episodes: list[Episode],
    *,
    schema: MiniWalleSchema,
    output_image_size: tuple[int, int],
) -> DatasetSpec:
    """根据全部 episode 推导 LeRobot 固定规格。"""

    first = episodes[0]
    fps = integer_fps(first.meta.action_fps, "action_fps")
    action_names = schema.action_names
    action_units = canonical_units(action_names)
    height, width = output_image_size
    image_shape = (height, width, 3)

    for episode in episodes:
        validate_compatible_episode(episode, fps=fps)
    return DatasetSpec(
        fps=fps,
        image_shape=image_shape,
        action_names=action_names,
        action_units=action_units,
        state_names=schema.state_names,
    )


def validate_compatible_episode(
    episode: Episode,
    *,
    fps: int,
) -> None:
    """确认单个 episode 与数据集规格兼容。"""

    if integer_fps(episode.meta.action_fps, "action_fps") != fps:
        raise ValueError(f"{episode.path}: mixed action_fps is not supported")
    validate_source_action_channels(episode.path, episode.meta.action_channels)
    probe_video(episode.video_path)


def canonical_units(names: tuple[str, ...]) -> tuple[str, ...]:
    """返回 canonical action/state 每个维度的单位。"""

    units: list[str] = []
    for name in names:
        if name in JOINT_SPEC_BY_NAME:
            units.append(JOINT_SPEC_BY_NAME[name].unit)
        elif name in CHASSIS_LIMITS:
            units.append(CHASSIS_LIMITS[name][2])
        else:
            raise KeyError(f"unknown canonical field: {name}")
    return tuple(units)


def build_lerobot_features(
    spec: DatasetSpec,
    *,
    image_key: str,
    image_storage: ImageStorage,
) -> dict[str, dict[str, object]]:
    """构造 LeRobot feature schema。"""

    if not image_key.startswith("observation.images."):
        raise ValueError("--image-key must start with observation.images.")
    return {
        OBS_STATE: {"dtype": "float32", "shape": (len(spec.state_names),), "names": list(spec.state_names)},
        image_key: {"dtype": image_storage, "shape": spec.image_shape, "names": ["height", "width", "channel"]},
        ACTION: {"dtype": "float32", "shape": (len(spec.action_names),), "names": list(spec.action_names)},
    }


def prepare_output(path: Path, *, overwrite: bool) -> None:
    """创建输出目录，必要时按参数覆盖。"""

    if path.exists() and not overwrite:
        raise FileExistsError(f"{path} already exists; pass --overwrite to replace it")
    if path.exists():
        shutil.rmtree(path)
    path.parent.mkdir(parents=True, exist_ok=True)


def write_dataset(
    dataset: LeRobotDataset,
    episodes: list[Episode],
    args: argparse.Namespace,
    spec: DatasetSpec,
    schema: MiniWalleSchema,
) -> list[EpisodeWriteSummary]:
    """把所有 episode 写入 LeRobotDataset。"""

    summaries: list[EpisodeWriteSummary] = []
    try:
        for episode in episodes:
            summaries.append(write_episode(dataset, episode, args, spec, schema))
            dataset.save_episode()
        dataset.finalize()
    except Exception:
        dataset.clear_episode_buffer(delete_images=True)
        raise
    return summaries


def write_episode(
    dataset: LeRobotDataset,
    episode: Episode,
    args: argparse.Namespace,
    spec: DatasetSpec,
    schema: MiniWalleSchema,
) -> EpisodeWriteSummary:
    """写入单个 episode。"""

    reader = VideoFrameReader(episode.video_path, output_size=spec.image_shape[:2])
    state = neutral_vector(schema, preset=args.neutral_preset)
    frames = dropped = clamped = 0
    try:
        for observation in episode.observations:
            action = canonical_action(observation, episode.meta, schema, preset=args.neutral_preset)
            frame_index, was_clamped = resolve_frame_index(
                observation,
                video_fps=episode.meta.video_fps,
                frame_count=reader.info.frame_count,
                mode=args.frame_oob,
            )
            if frame_index is None:
                dropped += 1
                continue
            dataset.add_frame(
                build_frame(args.image_key, reader, frame_index, state, action, episode.meta.instruction)
            )
            frames += 1
            clamped += int(was_clamped)
            state = next_state(state, action, args.state_mode)
    finally:
        reader.close()
    if frames == 0:
        raise ValueError(f"{episode.path}: no frames written")
    return EpisodeWriteSummary(
        episode.meta.episode_id,
        str(episode.path),
        episode.meta.instruction,
        frames,
        dropped,
        clamped,
    )


def build_frame(
    image_key: str,
    reader: VideoFrameReader,
    frame_index: int,
    state: np.ndarray,
    action: np.ndarray,
    task: str,
) -> dict[str, object]:
    """构造单帧 LeRobot 数据。"""

    return {
        OBS_STATE: state.copy(),
        image_key: reader.read_rgb(frame_index),
        ACTION: action.copy(),
        "task": task,
    }


def resize_bgr(frame: np.ndarray, output_size: tuple[int, int]) -> np.ndarray:
    """把 OpenCV BGR 帧缩放到目标 HEIGHT/WIDTH。"""

    height, width = output_size
    if frame.shape[:2] == (height, width):
        return frame
    source_pixels = int(frame.shape[0] * frame.shape[1])
    target_pixels = int(height * width)
    interpolation = cv2.INTER_AREA if target_pixels < source_pixels else cv2.INTER_LINEAR
    return cv2.resize(frame, (width, height), interpolation=interpolation)


def next_state(state: np.ndarray, action: np.ndarray, mode: StateMode) -> np.ndarray:
    """计算下一帧 observation.state。"""

    if mode == "previous_action":
        return action.copy()
    if mode == "neutral":
        return state
    raise ValueError(f"unsupported state mode: {mode}")


def canonical_action(
    observation: Observation,
    meta: EpisodeMeta,
    schema: MiniWalleSchema,
    *,
    preset: NeutralPreset,
) -> np.ndarray:
    """把 Isaac v3 4 维 action 映射到 body_chassis_v1 15 维 action。"""

    raw = {
        name: float(value)
        for name, value in zip(meta.action_channels, observation.action.tolist(), strict=True)
    }
    target = schema.neutral_state(preset=preset)
    target.update(
        {
            "head_pitch": raw["head_pitch_abs_deg"],
            "head_yaw": raw["head_yaw_abs_deg"],
            "chassis_linear_velocity": raw["base_linear_mps"] * 1000.0,
            "chassis_angular_velocity": raw["base_angular_degps"],
        }
    )
    return np.asarray(schema.vectorize_action(target, fill_neutral=False), dtype=np.float32)


def neutral_vector(schema: MiniWalleSchema, *, preset: NeutralPreset) -> np.ndarray:
    """返回首帧 observation.state 使用的 neutral canonical vector。"""

    neutral = schema.neutral_state(preset=preset)
    return np.asarray(schema.vectorize_state(neutral, fill_neutral=False), dtype=np.float32)


def resolve_frame_index(
    observation: Observation,
    *,
    video_fps: float,
    frame_count: int,
    mode: FrameOobMode,
) -> tuple[int | None, bool]:
    """把 observation 时间戳映射到视频帧号。"""

    frame_index = int(round(observation.timestamp_ms * video_fps / 1000.0))
    if 0 <= frame_index < frame_count:
        return frame_index, False
    if mode == "drop":
        return None, False
    if mode == "clamp":
        return min(max(frame_index, 0), frame_count - 1), True
    raise ValueError(f"frame index {frame_index} is outside video frame range [0, {frame_count - 1}]")


def probe_video(path: Path) -> VideoInfo:
    """读取视频基础信息。"""

    capture = cv2.VideoCapture(str(path))
    try:
        if not capture.isOpened():
            raise ValueError(f"cannot open video: {path}")
        return probe_open_capture(capture, path)
    finally:
        capture.release()


def probe_open_capture(capture: cv2.VideoCapture, path: Path) -> VideoInfo:
    """从已打开的视频句柄读取基础信息。"""

    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    if min(width, height, frame_count) <= 0 or fps <= 0:
        raise ValueError(f"invalid video metadata: {path}")
    return VideoInfo(width=width, height=height, fps=fps, frame_count=frame_count)


def print_plan(
    args: argparse.Namespace,
    episodes: list[Episode],
    skipped_episodes: list[SkippedEpisode],
    spec: DatasetSpec,
) -> None:
    """打印转换计划。"""

    total_observations = sum(len(episode.observations) for episode in episodes)
    skipped_observations = sum(item.frames for item in skipped_episodes)
    print(
        f"Converting {len(episodes)} episode(s), observations={total_observations}, "
        f"fps={spec.fps}, image_shape={spec.image_shape}, action_dim={len(spec.action_names)}"
    )
    print(
        f"Duration filter: min_duration_sec={args.min_duration_sec}, "
        f"skipped_episodes={len(skipped_episodes)}, skipped_observations={skipped_observations}"
    )
    for item in skipped_episodes[:20]:
        print(
            f"  skipped {item.episode_id}: duration_sec={item.duration_sec:.3f}, "
            f"frames={item.frames}, reason={item.reason}"
        )
    print(f"Input: {[str(path) for path in args.input]}")
    print(f"Output: {args.output}")
    print(f"Visual storage: {args.image_storage}")
    print(
        f"Video encoder: codec={args.video_codec}, preset={args.video_preset}, crf={args.video_crf}, "
        f"g={args.video_g}, streaming={args.streaming_encoding}, encoder_threads={args.encoder_threads}, "
        f"encoder_queue_maxsize={args.encoder_queue_maxsize}"
    )
    print(f"Profile: {CANONICAL_PROFILE}; state_mode={args.state_mode}; frame_oob={args.frame_oob}")
    print(f"Neutral preset: {args.neutral_preset}")


def write_conversion_metadata(
    output: Path,
    args: argparse.Namespace,
    spec: DatasetSpec,
    summaries: list[EpisodeWriteSummary],
    skipped_episodes: list[SkippedEpisode],
) -> None:
    """写入转换侧信息，便于复现和排查。"""

    payload = {
        "source": "miniwalle.isaac.vla_tasks_v3",
        "repo_id": args.repo_id,
        "image_key": args.image_key,
        "image_storage": args.image_storage,
        "video_codec": args.video_codec,
        "video_preset": args.video_preset,
        "video_crf": args.video_crf,
        "video_g": args.video_g,
        "streaming_encoding": args.streaming_encoding,
        "encoder_threads": args.encoder_threads,
        "encoder_queue_maxsize": args.encoder_queue_maxsize,
        "video_files_size_mb": args.video_files_size_mb,
        "canonical_profile": CANONICAL_PROFILE,
        "state_mode": args.state_mode,
        "neutral_preset": args.neutral_preset,
        "frame_oob": args.frame_oob,
        "min_duration_sec": args.min_duration_sec,
        "fps": spec.fps,
        "output_image_size": list(args.output_image_size),
        "image_shape": list(spec.image_shape),
        "state_names": list(spec.state_names),
        "action_names": list(spec.action_names),
        "action_units": list(spec.action_units),
        "episodes": [summary.__dict__ for summary in summaries],
        "skipped_episodes": [summary.__dict__ for summary in skipped_episodes],
    }
    path = output / "meta/isaac_vla_v3_conversion.json"
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def integer_fps(value: float, name: str) -> int:
    """读取 LeRobot 要求的整数 fps。"""

    fps = int(round(value))
    if abs(value - fps) > 1e-6:
        raise ValueError(f"{name} must be an integer fps for LeRobot, got {value}")
    return fps


def read_json(path: Path) -> dict[str, object]:
    """读取 JSON object。"""

    require_file(path)
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    return require_dict(payload, str(path))


def require_file(path: Path) -> None:
    """确认文件存在。"""

    if not path.is_file():
        raise FileNotFoundError(path)


def require_dict(value: object, name: str) -> dict[str, object]:
    """读取 dict 字段。"""

    if not isinstance(value, dict):
        raise ValueError(f"{name} must be an object")
    return value


def require_str(value: object, name: str) -> str:
    """读取非空字符串。"""

    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    return value.strip()


def require_str_list(value: object, name: str) -> list[str]:
    """读取字符串列表。"""

    if not isinstance(value, list):
        raise ValueError(f"{name} must be a list")
    return [require_str(item, name) for item in value]


def require_positive_float(value: object, name: str) -> float:
    """读取正浮点数。"""

    number = require_float(value, name)
    if number <= 0:
        raise ValueError(f"{name} must be positive")
    return number


def require_non_negative_int(value: object, name: str) -> int:
    """读取非负整数。"""

    if not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer")
    return value


def require_number_list(value: object, name: str) -> list[float]:
    """读取数字列表。"""

    if not isinstance(value, list):
        raise ValueError(f"{name} must be a list")
    return [require_float(item, name) for item in value]


def require_float(value: object, name: str) -> float:
    """读取有限数字。"""

    if not isinstance(value, (int, float)) or not np.isfinite(float(value)):
        raise ValueError(f"{name} must be a finite number")
    return float(value)


if __name__ == "__main__":
    main()
