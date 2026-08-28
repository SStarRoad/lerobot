#!/usr/bin/env python
"""启动 MiniWalle 使用的 SmolVLA gRPC PolicyServer。

这个文件只负责 GPU 侧模型服务边界：解析 checkpoint、加载 SmolVLA
policy、接收 LeRobot 风格 observation，并通过 LeRobot 官方
AsyncInference gRPC 协议返回 timed action chunk。

核心函数说明：
- ``resolve_checkpoint_path`` / ``resolve_latest_checkpoint`` 负责找到
  ``pretrained_model`` 目录。
- ``PreloadedSmolVLAPolicyServer`` 在服务启动时加载模型，并复用官方
  ``PolicyServer`` 的 observation queue 和 action chunk RPC。
- ``serve`` 负责装配 gRPC server，并在可选依赖存在时启用 health 与
  reflection。
"""

from __future__ import annotations

import argparse
from concurrent import futures
import logging
import os
import pickle  # nosec B403: LeRobot async inference 内部协议使用 pickle
from pathlib import Path
import sys
import threading
import time
from dataclasses import dataclass
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = REPO_ROOT / "src"
for import_root in (REPO_ROOT, SRC_ROOT):
    if str(import_root) not in sys.path:
        sys.path.insert(0, str(import_root))

os.environ.setdefault("HF_DATASETS_CACHE", str(REPO_ROOT / ".cache" / "hf_datasets"))
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import grpc
import torch

from lerobot.async_inference.configs import PolicyServerConfig
from lerobot.async_inference.helpers import RemotePolicyConfig, TimedAction, TimedObservation
from lerobot.async_inference.policy_server import PolicyServer
from lerobot.configs import PreTrainedConfig
from lerobot.processor import PolicyProcessorPipeline, policy_action_to_transition, transition_to_policy_action
from lerobot.transport import services_pb2, services_pb2_grpc
from lerobot.types import PolicyAction
from lerobot.utils.constants import ACTION, OBS_STATE


DEFAULT_CHECKPOINTS_DIR = (
    "outputs/train/"
    "miniwalle_smolvla_experiment8_exp7_15d_isaac_visual_60_20_20_bs4_unfreeze_vlm_5epoch/"
    "checkpoints"
)
DEFAULT_HOST = "0.0.0.0"
DEFAULT_PORT = 10002
DEFAULT_FPS = 10
DEFAULT_OBS_QUEUE_TIMEOUT = 2.0
DEFAULT_MAX_WORKERS = 4
POLICY_TYPE = "smolvla"
OBS_CONTEXT_IMAGE = "observation.images.context"
EXPECTED_OBSERVATION_KEYS = ("task", OBS_STATE, OBS_CONTEXT_IMAGE)
DEFAULT_OBSERVATION_RENAME_MAP = {
    "state": OBS_STATE,
    "image": OBS_CONTEXT_IMAGE,
    "context_image": OBS_CONTEXT_IMAGE,
    "observation.image": OBS_CONTEXT_IMAGE,
}

MINIWALLE_MODEL_NAMES_15 = (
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
    "left_arm",
    "right_arm",
    "chassis_linear_velocity",
    "chassis_angular_velocity",
)


@dataclass(frozen=True)
class CheckpointCandidate:
    """候选 checkpoint 目录及其训练 step。"""

    step: int
    source: Path


class CheckpointResolutionError(RuntimeError):
    """checkpoint 目录无法解析时抛出。"""


def parse_args() -> argparse.Namespace:
    """解析 gRPC policy server 的启动参数。"""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoints-dir", default=DEFAULT_CHECKPOINTS_DIR)
    parser.add_argument("--checkpoint", default="", help="Specific checkpoint dir or pretrained_model dir.")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--host", default=DEFAULT_HOST)
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--fps", type=int, default=DEFAULT_FPS)
    parser.add_argument(
        "--actions-per-chunk",
        type=int,
        default=0,
        help="Actions returned per GetActions call. 0 means checkpoint chunk_size.",
    )
    parser.add_argument(
        "--inference-latency",
        type=float,
        default=None,
        help="Target server-side inference latency. Defaults to 1/fps.",
    )
    parser.add_argument("--obs-queue-timeout", type=float, default=DEFAULT_OBS_QUEUE_TIMEOUT)
    parser.add_argument("--max-workers", type=int, default=DEFAULT_MAX_WORKERS)
    return parser.parse_args()


class PreloadedSmolVLAPolicyServer(PolicyServer):
    """预加载 SmolVLA checkpoint 的 LeRobot async inference server。

    官方 ``PolicyServer`` 默认由客户端通过 ``SendPolicyInstructions`` 指定
    policy path 和 device。本类把这些职责固定在 GPU 服务启动阶段，客户端只
    发送 LeRobot observation，并从 ``GetActions`` 取回 timed action chunk。
    """

    def __init__(
        self,
        config: PolicyServerConfig,
        *,
        checkpoint: Path,
        device: str,
        actions_per_chunk: int,
    ) -> None:
        super().__init__(config)
        self.checkpoint = checkpoint
        self.device = device
        self.policy_type = POLICY_TYPE
        self.policy = None
        self.lerobot_features = {}
        self.rename_map: dict[str, str] = {}
        self.preprocessor: PolicyProcessorPipeline[dict[str, Any], dict[str, Any]] | None = None
        self.postprocessor: PolicyProcessorPipeline[PolicyAction, PolicyAction] | None = None
        self._inference_lock = threading.Lock()

        self._load_policy(actions_per_chunk=actions_per_chunk)

    def _load_policy(self, *, actions_per_chunk: int) -> None:
        """加载 SmolVLA policy 和 checkpoint 中保存的 processor。"""

        if self.device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but torch.cuda.is_available() is false.")

        cfg = PreTrainedConfig.from_pretrained(self.checkpoint, local_files_only=True)
        if getattr(cfg, "type", "") != POLICY_TYPE:
            raise ValueError(f"expected a {POLICY_TYPE!r} checkpoint, got {getattr(cfg, 'type', None)!r}")
        cfg.device = self.device

        from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

        start = time.perf_counter()
        policy = SmolVLAPolicy.from_pretrained(self.checkpoint, config=cfg, local_files_only=True)
        policy.to(torch.device(self.device))
        policy.eval()

        self.policy = policy
        self.preprocessor = PolicyProcessorPipeline.from_pretrained(
            self.checkpoint,
            config_filename="policy_preprocessor.json",
            local_files_only=True,
            overrides={"device_processor": {"device": self.device}},
        )
        self.postprocessor = PolicyProcessorPipeline.from_pretrained(
            self.checkpoint,
            config_filename="policy_postprocessor.json",
            local_files_only=True,
            to_transition=policy_action_to_transition,
            to_output=transition_to_policy_action,
        )

        chunk_size = int(getattr(cfg, "chunk_size", 0) or 0)
        self.actions_per_chunk = int(actions_per_chunk or chunk_size)
        if self.actions_per_chunk <= 0:
            raise ValueError("actions_per_chunk must be positive or checkpoint config must define chunk_size.")
        if chunk_size and self.actions_per_chunk > chunk_size:
            raise ValueError(
                f"actions_per_chunk={self.actions_per_chunk} exceeds checkpoint chunk_size={chunk_size}."
            )

        elapsed = time.perf_counter() - start
        self.logger.info("Loaded SmolVLA checkpoint in %.2fs", elapsed)
        self._log_policy_metadata(cfg)

    def _log_policy_metadata(self, cfg: Any) -> None:
        """打印客户端接入需要核对的模型元信息。"""

        state_feature = (getattr(cfg, "input_features", {}) or {}).get(OBS_STATE)
        action_feature = getattr(cfg, "action_feature", None) or (getattr(cfg, "output_features", {}) or {}).get(
            ACTION
        )
        state_dim = feature_dim(state_feature)
        action_dim = feature_dim(action_feature)
        image_shapes = {
            key: list(getattr(feature, "shape", ()))
            for key, feature in (getattr(cfg, "image_features", {}) or {}).items()
        }
        self.logger.info("host=%s port=%s", self.config.host, self.config.port)
        self.logger.info("policy_type=%s", self.policy_type)
        self.logger.info("checkpoint=%s", self.checkpoint)
        self.logger.info("device=%s", self.device)
        self.logger.info("fps=%s inference_latency=%s", self.config.fps, self.config.inference_latency)
        self.logger.info(
            "actions_per_chunk=%s checkpoint_chunk_size=%s",
            self.actions_per_chunk,
            getattr(cfg, "chunk_size", None),
        )
        self.logger.info("expected_observation_keys=%s", list(EXPECTED_OBSERVATION_KEYS))
        self.logger.info("image_features=%s", image_shapes)
        self.logger.info("model_state_names=%s", names_for_dim(state_dim))
        self.logger.info("model_action_names=%s", names_for_dim(action_dim))

    def SendPolicyInstructions(self, request, context):  # noqa: N802
        """接收客户端握手信息，但不允许客户端重载服务端模型。"""

        if not self.running:
            self.logger.warning("Server is not running. Ignoring policy instructions.")
            return services_pb2.Empty()

        if not request.data:
            return services_pb2.Empty()

        try:
            policy_specs = pickle.loads(request.data)  # nosec B301: LeRobot 内部客户端协议
        except Exception as exc:  # noqa: BLE001
            self.logger.warning("Ignoring unreadable policy instructions: %s", exc)
            return services_pb2.Empty()

        if not isinstance(policy_specs, RemotePolicyConfig):
            self.logger.warning("Ignoring policy instructions of type %s", type(policy_specs).__name__)
            return services_pb2.Empty()

        if policy_specs.policy_type and policy_specs.policy_type != self.policy_type:
            self.logger.warning(
                "Client requested policy_type=%s; serving preloaded policy_type=%s",
                policy_specs.policy_type,
                self.policy_type,
            )
        if policy_specs.pretrained_name_or_path and str(policy_specs.pretrained_name_or_path) != str(
            self.checkpoint
        ):
            self.logger.info(
                "Client pretrained path %s is ignored; using preloaded checkpoint %s",
                policy_specs.pretrained_name_or_path,
                self.checkpoint,
            )
        if policy_specs.device and policy_specs.device != self.device:
            self.logger.info("Client device %s is ignored; using server device %s", policy_specs.device, self.device)
        if policy_specs.actions_per_chunk and int(policy_specs.actions_per_chunk) != self.actions_per_chunk:
            self.logger.info(
                "Client actions_per_chunk=%s is ignored; using server actions_per_chunk=%s",
                policy_specs.actions_per_chunk,
                self.actions_per_chunk,
            )
        self.rename_map = dict(policy_specs.rename_map or {})
        if self.rename_map:
            self.logger.info("Client observation rename_map=%s", self.rename_map)
        return services_pb2.Empty()

    def _obs_sanity_checks(self, obs: TimedObservation, previous_obs: TimedObservation) -> bool:
        """用 LeRobot observation.state 直接判断 observation 是否足够不同。"""

        with self._predicted_timesteps_lock:
            if obs.get_timestep() in self._predicted_timesteps:
                self.logger.debug("Skipping observation #%s - timestep predicted already", obs.get_timestep())
                return False

        try:
            current = coerce_state_tensor(obs.get_observation()[OBS_STATE], self.state_dim)
            previous = coerce_state_tensor(previous_obs.get_observation()[OBS_STATE], self.state_dim)
        except Exception as exc:  # noqa: BLE001
            self.logger.debug("State similarity check skipped: %s", exc)
            return True

        return bool(torch.linalg.norm(current - previous) >= 1)

    def _predict_action_chunk(self, observation_t: TimedObservation) -> list[TimedAction]:
        """对单条 LeRobot observation 运行 SmolVLA action chunk 推理。"""

        start_prepare = time.perf_counter()
        observation = self._prepare_lerobot_observation(observation_t.get_observation())
        prepare_time = time.perf_counter() - start_prepare

        with self._inference_lock:
            start_preprocess = time.perf_counter()
            observation = self.preprocessor(observation)
            self.last_processed_obs = observation_t
            preprocessing_time = time.perf_counter() - start_preprocess

            start_inference = time.perf_counter()
            action_tensor = self._get_action_chunk(observation)
            inference_time = time.perf_counter() - start_inference

            start_postprocess = time.perf_counter()
            _, chunk_size, _ = action_tensor.shape
            processed_actions = [self.postprocessor(action_tensor[:, i, :]) for i in range(chunk_size)]
            action_tensor = torch.stack(processed_actions, dim=1).squeeze(0).detach().cpu()
            postprocessing_time = time.perf_counter() - start_postprocess

        action_chunk = self._time_action_chunk(
            observation_t.get_timestamp(),
            [row.tolist() for row in action_tensor],
            observation_t.get_timestep(),
        )
        self.logger.info(
            "Observation %s | prepare=%.1fms preprocess=%.1fms inference=%.1fms postprocess=%.1fms shape=%s",
            observation_t.get_timestep(),
            prepare_time * 1000,
            preprocessing_time * 1000,
            inference_time * 1000,
            postprocessing_time * 1000,
            tuple(action_tensor.shape),
        )
        return action_chunk

    def _prepare_lerobot_observation(self, raw_observation: dict[str, Any]) -> dict[str, Any]:
        """校验并张量化客户端已经转换好的 LeRobot observation。"""

        if not isinstance(raw_observation, dict):
            raise ValueError("TimedObservation.observation must be a dict.")

        raw_keys = sorted(str(key) for key in raw_observation)
        raw_observation = apply_observation_rename_map(raw_observation, self.rename_map)
        missing = [key for key in EXPECTED_OBSERVATION_KEYS if key not in raw_observation]
        if missing:
            raise ValueError(
                f"observation is missing required keys: {missing}; "
                f"available keys before rename={raw_keys}; rename_map={self.rename_map}"
            )

        observation: dict[str, Any] = {
            "task": str(raw_observation["task"]),
            OBS_STATE: coerce_state_tensor(raw_observation[OBS_STATE], self.state_dim),
        }
        for key, shape in self.image_shapes.items():
            if key not in raw_observation:
                raise ValueError(f"observation is missing required image key: {key}")
            observation[key] = coerce_image_tensor(raw_observation[key], shape)
        return observation

    @property
    def state_dim(self) -> int:
        """返回 checkpoint 要求的 state 维度。"""

        feature = self.policy.config.robot_state_feature
        dim = feature_dim(feature)
        if dim <= 0:
            raise ValueError("checkpoint does not define observation.state shape.")
        return dim

    @property
    def image_shapes(self) -> dict[str, tuple[int, int, int]]:
        """返回 checkpoint 要求的图像 key 与 CHW shape。"""

        shapes = {}
        for key, feature in self.policy.config.image_features.items():
            shape = tuple(int(value) for value in getattr(feature, "shape", ()))
            if len(shape) != 3:
                raise ValueError(f"image feature {key!r} must be CHW, got {shape}")
            shapes[key] = shape
        return shapes


def apply_observation_rename_map(raw_observation: dict[str, Any], rename_map: dict[str, str]) -> dict[str, Any]:
    """应用客户端 rename_map 和少量通用调试 alias。"""

    combined_map = {**DEFAULT_OBSERVATION_RENAME_MAP, **rename_map}
    observation: dict[str, Any] = {}
    for key, value in raw_observation.items():
        observation[combined_map.get(str(key), str(key))] = value
    return observation


def coerce_state_tensor(value: Any, expected_dim: int) -> torch.Tensor:
    """把 state list/array/tensor 转成 float32 tensor，并校验维度。"""

    tensor = torch.as_tensor(value, dtype=torch.float32)
    if tensor.ndim == 1 and int(tensor.shape[0]) == expected_dim:
        return tensor.contiguous()
    if tensor.ndim == 2 and int(tensor.shape[0]) == 1 and int(tensor.shape[1]) == expected_dim:
        return tensor.contiguous()
    raise ValueError(
        f"{OBS_STATE} must have shape ({expected_dim},) or (1, {expected_dim}), got {tuple(tensor.shape)}"
    )


def coerce_image_tensor(value: Any, expected_shape: tuple[int, int, int]) -> torch.Tensor:
    """把 CHW/HWC/BCHW/BHWC 图像转成 float32 CHW 或 BCHW tensor。"""

    channels, height, width = expected_shape
    tensor = torch.as_tensor(value)
    if tensor.ndim == 3:
        if tuple(int(dim) for dim in tensor.shape) == expected_shape:
            pass
        elif int(tensor.shape[-1]) == channels:
            tensor = tensor.permute(2, 0, 1)
        else:
            raise ValueError(f"image must be CHW or HWC, got {tuple(tensor.shape)}")
        expected = expected_shape
    elif tensor.ndim == 4:
        if int(tensor.shape[0]) != 1:
            raise ValueError(f"image batch size must be 1, got {tuple(tensor.shape)}")
        if tuple(int(dim) for dim in tensor.shape[1:]) == expected_shape:
            pass
        elif int(tensor.shape[-1]) == channels:
            tensor = tensor.permute(0, 3, 1, 2)
        else:
            raise ValueError(f"batched image must be BCHW or BHWC, got {tuple(tensor.shape)}")
        expected = (1, channels, height, width)
    else:
        raise ValueError(f"image must be 3D or 4D, got {tuple(tensor.shape)}")

    tensor = tensor.to(dtype=torch.float32)
    if tensor.numel() and float(tensor.max().item()) > 1.5:
        tensor = tensor / 255.0
    if tuple(int(dim) for dim in tensor.shape) != expected:
        raise ValueError(f"image shape must be {expected}, got {tuple(tensor.shape)}")
    return tensor.clamp(0.0, 1.0).contiguous()


def feature_dim(feature: Any) -> int:
    """读取 LeRobot PolicyFeature 的一维 shape。"""

    shape = getattr(feature, "shape", None)
    if not shape:
        return 0
    return int(shape[0])


def names_for_dim(dim: int) -> list[str]:
    """返回当前 MiniWalle checkpoint 的字段名；未知维度退化为 dim_N。"""

    if dim == len(MINIWALLE_MODEL_NAMES_15):
        return list(MINIWALLE_MODEL_NAMES_15)
    return [f"dim_{index}" for index in range(max(0, dim))]


def resolve_repo_path(value: str | Path) -> Path:
    """把相对路径解析到 lerobot repo 根目录。"""

    path = Path(value)
    if path.is_absolute():
        return path
    return REPO_ROOT / path


def resolve_checkpoint_path(path: Path) -> Path:
    """解析 checkpoint 或 pretrained_model 目录。"""

    if (path / "config.json").is_file():
        return path
    pretrained_model = path / "pretrained_model"
    if (pretrained_model / "config.json").is_file():
        return pretrained_model
    raise CheckpointResolutionError(f"could not find pretrained_model config in {path}")


def resolve_latest_checkpoint(checkpoints_dir: Path) -> Path:
    """从 checkpoints 目录中选择 step 最大的 checkpoint。"""

    candidates = discover_checkpoint_candidates(checkpoints_dir)
    if not candidates:
        raise CheckpointResolutionError(f"no checkpoint directories found under {checkpoints_dir}")
    return resolve_checkpoint_path(max(candidates, key=lambda item: item.step).source)


def discover_checkpoint_candidates(checkpoints_dir: Path) -> list[CheckpointCandidate]:
    """发现 checkpoints 目录下的数字 step 子目录。"""

    if not checkpoints_dir.is_dir():
        return []
    candidates = []
    for path in checkpoints_dir.iterdir():
        if path.is_dir() and path.name.isdigit() and (path / "pretrained_model" / "config.json").is_file():
            candidates.append(CheckpointCandidate(step=int(path.name), source=path))
    return candidates


def add_optional_health_and_reflection(server: grpc.Server, service_names: list[str]) -> list[str]:
    """在可选依赖存在时启用 gRPC health 与 reflection。"""

    enabled = list(service_names)
    try:
        from grpc_health.v1 import health, health_pb2, health_pb2_grpc
    except ImportError:
        logging.info("grpcio-health-checking is not installed; health service disabled.")
    else:
        health_servicer = health.HealthServicer()
        health_pb2_grpc.add_HealthServicer_to_server(health_servicer, server)
        health_servicer.set("", health_pb2.HealthCheckResponse.SERVING)
        for service_name in service_names:
            health_servicer.set(service_name, health_pb2.HealthCheckResponse.SERVING)
        enabled.append(health.SERVICE_NAME)

    try:
        from grpc_reflection.v1alpha import reflection
    except ImportError:
        logging.info("grpcio-reflection is not installed; reflection service disabled.")
    else:
        enabled.append(reflection.SERVICE_NAME)
        reflection.enable_server_reflection(tuple(enabled), server)
    return enabled


def serve(args: argparse.Namespace) -> None:
    """启动预加载 SmolVLA 的 gRPC PolicyServer。"""

    checkpoint = (
        resolve_checkpoint_path(resolve_repo_path(args.checkpoint))
        if args.checkpoint
        else resolve_latest_checkpoint(resolve_repo_path(args.checkpoints_dir))
    )
    inference_latency = args.inference_latency
    if inference_latency is None:
        inference_latency = 1.0 / float(args.fps)
    config = PolicyServerConfig(
        host=args.host,
        port=args.port,
        fps=args.fps,
        inference_latency=inference_latency,
        obs_queue_timeout=args.obs_queue_timeout,
    )
    policy_server = PreloadedSmolVLAPolicyServer(
        config,
        checkpoint=checkpoint,
        device=args.device,
        actions_per_chunk=args.actions_per_chunk,
    )

    server = grpc.server(futures.ThreadPoolExecutor(max_workers=args.max_workers))
    services_pb2_grpc.add_AsyncInferenceServicer_to_server(policy_server, server)
    service_names = [services_pb2.DESCRIPTOR.services_by_name["AsyncInference"].full_name]
    enabled_services = add_optional_health_and_reflection(server, service_names)

    address = f"{args.host}:{args.port}"
    bound_port = server.add_insecure_port(address)
    if bound_port == 0:
        raise RuntimeError(f"failed to bind gRPC server to {address}")

    policy_server.logger.info("SmolVLA PolicyServer started on %s", address)
    policy_server.logger.info("enabled_grpc_services=%s", enabled_services)
    server.start()
    try:
        server.wait_for_termination()
    except KeyboardInterrupt:
        policy_server.logger.info("Stopping SmolVLA PolicyServer...")
        policy_server.stop()
        server.stop(grace=2).wait()


def main() -> None:
    """命令行入口。"""

    serve(parse_args())


if __name__ == "__main__":
    main()
