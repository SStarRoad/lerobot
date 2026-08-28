#!/usr/bin/env python
"""Train SmolVLA's action expert on MiniWalle dance motion data.

This script intentionally bypasses ``lerobot-train`` for the first MiniWalle
prototype so that the local VLM path, dataset-derived feature space, and fresh
processors are all explicit.
"""

from __future__ import annotations

import argparse
from bisect import bisect_right
from dataclasses import dataclass
import json
import math
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import torch
import yaml
from torch.utils.data import DataLoader, Sampler

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

os.environ.setdefault("HF_DATASETS_CACHE", "/tmp/hf_datasets")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

from lerobot.common.train_utils import (  # noqa: E402
    get_step_checkpoint_dir,
    save_training_state,
)
from lerobot.configs import FeatureType, PreTrainedConfig  # noqa: E402
from lerobot.datasets.dataset_metadata import LeRobotDatasetMetadata  # noqa: E402
from lerobot.datasets.factory import resolve_delta_timestamps  # noqa: E402
from lerobot.datasets.lerobot_dataset import LeRobotDataset  # noqa: E402
from lerobot.datasets.sampler import InstructionAlignedSampler  # noqa: E402
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy  # noqa: E402
from lerobot.policies.smolvla.processor_smolvla import make_smolvla_pre_post_processors  # noqa: E402
from lerobot.utils.constants import ACTION, CHECKPOINTS_DIR, PRETRAINED_MODEL_DIR  # noqa: E402
from lerobot.utils.feature_utils import dataset_to_policy_features  # noqa: E402
from vla_wa.robot_schema.miniwalle_schema import (  # noqa: E402
    ACTION_PROFILES,
    CHASSIS_LIMITS,
    JOINT_SPEC_BY_NAME,
    STATE_PROFILES,
)


DEFAULT_DATASET_ROOT = "vla_wa/data/lerobot_dataset/miniwalle_dance_text2action_v1"
DEFAULT_REPO_ID = "local/miniwalle_dance_text2action_v1"
DEFAULT_POLICY_PATH = "vla_wa/models/smolvla_base"
DEFAULT_VLM_PATH = "vla_wa/models/SmolVLM2-500M-Video-Instruct"
DEFAULT_OUTPUT_DIR = "outputs/train/miniwalle_smolvla_dance_text2action_v1"
DEFAULT_VISUAL_KEY = "observation.images.context"
DEFAULT_VISUAL_SHAPE_CHW = (3, 288, 512)
BODY_CHASSIS_PROFILE = "body_chassis_v1"


@dataclass(frozen=True)
class MiniWalleSourceSpec:
    name: str
    root: Path
    repo_id: str
    weight: float = 1.0
    mock_visual: bool = False
    instruction_aligned_sampling: bool = False


@dataclass
class MiniWalleRuntimeSource:
    spec: MiniWalleSourceSpec
    dataset: LeRobotDataset
    valid_indices: list[int]


@dataclass
class MiniWalleMixedMetadata:
    repo_id: str
    root: Path | None
    features: dict[str, dict[str, Any]]
    stats: dict[str, dict[str, Any]]
    fps: int
    total_episodes: int
    total_frames: int
    total_tasks: int
    source_specs: list[MiniWalleSourceSpec]
    source_metas: list[LeRobotDatasetMetadata]
    image_key: str
    image_shape_chw: tuple[int, int, int]
    source_sampling: str
    samples_per_epoch: int | None


def parse_args() -> argparse.Namespace:
    config_parser = argparse.ArgumentParser(add_help=False)
    config_parser.add_argument("--config", default=None, help="Experiment yaml config path.")
    config_args, _ = config_parser.parse_known_args()
    experiment_config = load_experiment_config(config_args.config)

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=config_args.config, help="Experiment yaml config path.")
    parser.add_argument("--dataset-root", default=DEFAULT_DATASET_ROOT)
    parser.add_argument("--repo-id", default=DEFAULT_REPO_ID)
    parser.add_argument("--policy-path", default=DEFAULT_POLICY_PATH)
    parser.add_argument("--vlm-path", default=DEFAULT_VLM_PATH)
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--revision", default="v3.0")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--steps", type=int, default=20_000)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument(
        "--samples-per-epoch",
        type=int,
        default=None,
        help="Override the sampler length used to define one mixed-data epoch.",
    )
    parser.add_argument("--save-freq", type=int, default=5_000)
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=None,
        help="Number of future action steps predicted per model invocation. Defaults to policy config.",
    )
    parser.add_argument(
        "--n-action-steps",
        type=int,
        default=None,
        help="Number of predicted action steps used for execution. Defaults to --chunk-size or policy config.",
    )
    parser.add_argument(
        "--save-steps",
        default="",
        help="Comma-separated extra checkpoint steps to save, e.g. 10,100,1000.",
    )
    parser.add_argument("--log-freq", type=int, default=20)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=1000)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--weight-decay", type=float, default=None)
    parser.add_argument("--grad-clip-norm", type=float, default=None)
    parser.add_argument("--freeze-vision-encoder", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--train-expert-only", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--train-state-proj", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--load-vlm-weights", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--action-velocity-loss-weight", type=float, default=0.0)
    parser.add_argument("--action-velocity-huber-delta", type=float, default=1.0)
    parser.add_argument("--action-denorm-velocity-cap-loss-weight", type=float, default=0.0)
    parser.add_argument("--action-denorm-velocity-cap-max-speed-scale", type=float, default=1.0)
    parser.add_argument("--action-denorm-acceleration-loss-weight", type=float, default=0.0)
    parser.add_argument("--action-denorm-acceleration-huber-delta", type=float, default=1.0)
    parser.add_argument("--wandb-enabled", action="store_true", default=None)
    parser.add_argument("--wandb-mode", default=None)
    parser.add_argument("--wandb-project", default=None)
    parser.add_argument("--strict", action="store_true", help="Strictly load pretrained policy weights.")
    parser.add_argument(
        "--instruction-aligned-sampling",
        action="store_true",
        help=(
            "For episode_type=instruction_aligned_episode, sample obs starts only from "
            "allowed_obs_start_frame_ranges; regular episodes keep default frame-level sampling."
        ),
    )
    parser.add_argument("--dry-run", action="store_true", help="Build everything and run one no-update batch.")
    parser.add_argument(
        "--print-trainable",
        action="store_true",
        help="Print every trainable parameter name instead of only a summary.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow writing into an existing output directory.",
    )
    apply_experiment_config_defaults(parser, experiment_config)
    return parser.parse_args()


def load_experiment_config(config_path: str | None) -> dict[str, Any]:
    if not config_path:
        return {}
    path = Path(config_path)
    if not path.is_absolute():
        path = REPO_ROOT / path
    with path.open("r", encoding="utf-8") as f:
        payload = yaml.safe_load(f) or {}
    if not isinstance(payload, dict):
        raise ValueError(f"{path} must contain a yaml mapping")
    payload["_config_path"] = str(path)
    return payload


def apply_experiment_config_defaults(parser: argparse.ArgumentParser, config: dict[str, Any]) -> None:
    if not config:
        return
    experiment = config.get("experiment") or {}
    dataset = config.get("dataset") or {}
    policy = config.get("policy") or {}
    train_config = config.get("train") or {}
    loss = config.get("loss") or {}
    action_velocity = loss.get("action_velocity") or {}
    denorm_velocity_cap = loss.get("action_denorm_velocity_cap") or {}
    denorm_acceleration = loss.get("action_denorm_acceleration") or {}
    tracking = config.get("tracking") or {}

    defaults: dict[str, Any] = {
        "dataset_root": dataset.get("root"),
        "repo_id": dataset.get("repo_id"),
        "policy_path": policy.get("policy_path"),
        "vlm_path": policy.get("vlm_path"),
        "output_dir": experiment.get("output_dir"),
        "device": train_config.get("device"),
        "batch_size": train_config.get("batch_size"),
        "steps": train_config.get("steps"),
        "epochs": train_config.get("epochs"),
        "samples_per_epoch": train_config.get("samples_per_epoch") or dataset.get("samples_per_epoch"),
        "save_freq": train_config.get("save_freq"),
        "log_freq": train_config.get("log_freq"),
        "num_workers": train_config.get("num_workers"),
        "seed": train_config.get("seed"),
        "lr": train_config.get("lr"),
        "weight_decay": train_config.get("weight_decay"),
        "grad_clip_norm": train_config.get("grad_clip_norm"),
        "chunk_size": policy.get("chunk_size"),
        "n_action_steps": policy.get("n_action_steps"),
        "freeze_vision_encoder": policy.get("freeze_vision_encoder"),
        "train_expert_only": policy.get("train_expert_only"),
        "train_state_proj": policy.get("train_state_proj"),
        "load_vlm_weights": policy.get("load_vlm_weights"),
        "action_velocity_huber_delta": action_velocity.get("huber_delta"),
        "action_denorm_velocity_cap_max_speed_scale": denorm_velocity_cap.get("max_speed_scale"),
        "action_denorm_acceleration_huber_delta": denorm_acceleration.get("huber_delta"),
        "wandb_mode": tracking.get("mode"),
        "wandb_project": tracking.get("project"),
    }
    if train_config.get("save_steps") is not None:
        defaults["save_steps"] = ",".join(str(step) for step in train_config["save_steps"])
    if bool(dataset.get("instruction_aligned_sampling", False)):
        defaults["instruction_aligned_sampling"] = True
    if bool(train_config.get("overwrite", False)):
        defaults["overwrite"] = True
    if bool(train_config.get("dry_run", False)):
        defaults["dry_run"] = True
    if bool(action_velocity.get("enabled", False)):
        defaults["action_velocity_loss_weight"] = action_velocity.get("weight", 0.0)
    if bool(denorm_velocity_cap.get("enabled", False)):
        defaults["action_denorm_velocity_cap_loss_weight"] = denorm_velocity_cap.get("weight", 0.0)
    if bool(denorm_acceleration.get("enabled", False)):
        defaults["action_denorm_acceleration_loss_weight"] = denorm_acceleration.get("weight", 0.0)
    if bool(tracking.get("enabled", False)) and tracking.get("backend", "wandb") == "wandb":
        defaults["wandb_enabled"] = True

    parser.set_defaults(**{key: value for key, value in defaults.items() if value is not None})


def main() -> None:
    args = parse_args()
    experiment_config = load_experiment_config(args.config)
    set_seed(args.seed)

    dataset_root = Path(args.dataset_root)
    policy_path = Path(args.policy_path)
    vlm_path = Path(args.vlm_path)
    output_dir = Path(args.output_dir)

    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but torch.cuda.is_available() is false.")
    device = torch.device(args.device)

    if output_dir.exists() and any(output_dir.iterdir()) and not (args.overwrite or args.dry_run):
        raise FileExistsError(f"{output_dir} already exists; pass --overwrite to write into it")

    meta = make_training_metadata(args, experiment_config, dataset_root)
    cfg = build_config(args, meta, policy_path, vlm_path, device)
    preprocessor, postprocessor = make_smolvla_pre_post_processors(cfg, meta.stats)
    policy = SmolVLAPolicy.from_pretrained(
        policy_path,
        config=cfg,
        local_files_only=True,
        strict=args.strict,
    )
    policy.to(device)
    policy.train()

    print_dataset_summary(meta, cfg)
    print_trainable_summary(policy, print_names=args.print_trainable)

    dataset, sampler, shuffle, train_sample_count = make_training_dataset(
        args=args,
        cfg=cfg,
        meta=meta,
        experiment_config=experiment_config,
        dataset_root=dataset_root,
    )
    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=shuffle,
        sampler=sampler,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
        drop_last=False,
        persistent_workers=args.num_workers > 0,
    )

    args.train_samples = int(train_sample_count)
    args.steps, args.steps_per_epoch, epoch_save_steps = resolve_training_schedule(args, train_sample_count)
    save_steps = parse_save_steps(args.save_steps) | epoch_save_steps
    args.resolved_save_steps = sorted(save_steps)
    print_training_schedule(args)

    optimizer = torch.optim.AdamW(
        (p for p in policy.parameters() if p.requires_grad),
        lr=cfg.optimizer_lr,
        betas=tuple(cfg.optimizer_betas),
        eps=cfg.optimizer_eps,
        weight_decay=cfg.optimizer_weight_decay,
    )
    scheduler = make_scheduler(optimizer, cfg, args.steps)
    grad_clip_norm = args.grad_clip_norm if args.grad_clip_norm is not None else cfg.optimizer_grad_clip_norm

    if args.dry_run:
        batch = next(iter(dataloader))
        batch = preprocessor(batch)
        with torch.no_grad():
            loss, info = policy(batch)
        print(f"dry_run_loss={float(loss.detach().cpu()):.6f}")
        print(f"dry_run_info={json.dumps(info, ensure_ascii=False)}")
        return

    output_dir.mkdir(parents=True, exist_ok=True)
    save_run_config(output_dir, args, cfg, meta)
    tracker = init_tracker(args, cfg, meta, output_dir)
    try:
        train(
            policy=policy,
            preprocessor=preprocessor,
            postprocessor=postprocessor,
            dataloader=dataloader,
            optimizer=optimizer,
            scheduler=scheduler,
            output_dir=output_dir,
            steps=args.steps,
            save_freq=args.save_freq,
            save_steps=save_steps,
            log_freq=args.log_freq,
            grad_clip_norm=grad_clip_norm,
            tracker=tracker,
        )
    finally:
        tracker.finish()


def make_training_metadata(
    args: argparse.Namespace,
    experiment_config: dict[str, Any],
    dataset_root: Path,
) -> LeRobotDatasetMetadata | MiniWalleMixedMetadata:
    dataset_config = experiment_config.get("dataset") or {}
    if not is_mixed_dataset_config(dataset_config):
        return LeRobotDatasetMetadata(args.repo_id, root=dataset_root, revision=args.revision)

    source_specs = parse_mixed_source_specs(dataset_config)
    source_metas = [
        LeRobotDatasetMetadata(spec.repo_id, root=spec.root, revision=args.revision) for spec in source_specs
    ]
    return build_mixed_metadata(
        source_specs=source_specs,
        source_metas=source_metas,
        dataset_config=dataset_config,
        samples_per_epoch=args.samples_per_epoch,
    )


def is_mixed_dataset_config(dataset_config: dict[str, Any]) -> bool:
    return bool(dataset_config.get("sources")) or dataset_config.get("type") == "miniwalle_mixed_visual"


def parse_mixed_source_specs(dataset_config: dict[str, Any]) -> list[MiniWalleSourceSpec]:
    raw_sources = dataset_config.get("sources")
    if not isinstance(raw_sources, list) or not raw_sources:
        raise ValueError("mixed dataset config requires a non-empty dataset.sources list")

    specs: list[MiniWalleSourceSpec] = []
    for index, raw_source in enumerate(raw_sources):
        if not isinstance(raw_source, dict):
            raise ValueError(f"dataset.sources[{index}] must be a mapping")
        if raw_source.get("enabled", True) is False:
            continue
        root_value = raw_source.get("root")
        repo_id = raw_source.get("repo_id")
        if not root_value or not repo_id:
            raise ValueError(f"dataset.sources[{index}] requires root and repo_id")
        root = resolve_repo_path(root_value)
        name = str(raw_source.get("name") or repo_id).replace("/", "_")
        weight = float(raw_source.get("weight", 1.0))
        if weight <= 0:
            raise ValueError(f"dataset.sources[{index}].weight must be positive, got {weight}")
        specs.append(
            MiniWalleSourceSpec(
                name=name,
                root=root,
                repo_id=str(repo_id),
                weight=weight,
                mock_visual=bool(raw_source.get("mock_visual", False)),
                instruction_aligned_sampling=bool(
                    raw_source.get(
                        "instruction_aligned_sampling",
                        raw_source.get("instruction_aligned", False),
                    )
                ),
            )
        )

    if not specs:
        raise ValueError("mixed dataset config has no enabled sources")
    return specs


def resolve_repo_path(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else REPO_ROOT / path


def build_mixed_metadata(
    *,
    source_specs: list[MiniWalleSourceSpec],
    source_metas: list[LeRobotDatasetMetadata],
    dataset_config: dict[str, Any],
    samples_per_epoch: int | None,
) -> MiniWalleMixedMetadata:
    image_key = str(dataset_config.get("image_key") or DEFAULT_VISUAL_KEY)
    image_shape_chw = resolve_image_shape_chw(dataset_config.get("image_shape"))
    image_shape_hwc = [image_shape_chw[1], image_shape_chw[2], image_shape_chw[0]]
    source_sampling = str(dataset_config.get("source_sampling") or "balanced")
    if source_sampling not in {"balanced", "weighted", "proportional"}:
        raise ValueError(
            f"dataset.source_sampling must be balanced, weighted, or proportional; got {source_sampling!r}"
        )

    fps_values = {int(meta.fps) for meta in source_metas}
    if len(fps_values) != 1:
        raise ValueError(f"mixed sources must share fps, got {sorted(fps_values)}")

    state_names = list(STATE_PROFILES[BODY_CHASSIS_PROFILE])
    action_names = list(ACTION_PROFILES[BODY_CHASSIS_PROFILE])
    for spec, meta in zip(source_specs, source_metas, strict=True):
        validate_mixed_source_meta(
            spec=spec,
            meta=meta,
            state_names=state_names,
            action_names=action_names,
            image_key=image_key,
            image_shape_hwc=image_shape_hwc,
        )

    features = {
        "observation.state": {
            "dtype": "float32",
            "shape": [len(state_names)],
            "names": state_names,
        },
        image_key: {
            "dtype": "video",
            "shape": image_shape_hwc,
            "names": ["height", "width", "channel"],
        },
        ACTION: {
            "dtype": "float32",
            "shape": [len(action_names)],
            "names": action_names,
        },
    }
    total_frames = sum(int(meta.total_frames) for meta in source_metas)
    stats = {
        "observation.state": pool_vector_stats(source_metas, "observation.state"),
        ACTION: pool_vector_stats(source_metas, ACTION),
        image_key: zero_visual_stats(total_frames),
    }
    return MiniWalleMixedMetadata(
        repo_id=str(dataset_config.get("repo_id") or "local/miniwalle_mixed_visual_body_chassis_v1"),
        root=None,
        features=features,
        stats=stats,
        fps=next(iter(fps_values)),
        total_episodes=sum(int(meta.total_episodes) for meta in source_metas),
        total_frames=total_frames,
        total_tasks=sum(int(meta.total_tasks) for meta in source_metas),
        source_specs=source_specs,
        source_metas=source_metas,
        image_key=image_key,
        image_shape_chw=image_shape_chw,
        source_sampling=source_sampling,
        samples_per_epoch=samples_per_epoch,
    )


def resolve_image_shape_chw(value: Any) -> tuple[int, int, int]:
    if value is None:
        return DEFAULT_VISUAL_SHAPE_CHW
    if not isinstance(value, (list, tuple)) or len(value) != 3:
        raise ValueError(f"dataset.image_shape must be a 3-item list, got {value!r}")
    shape = tuple(int(x) for x in value)
    if shape[0] == 3:
        return shape
    if shape[2] == 3:
        return (shape[2], shape[0], shape[1])
    raise ValueError(f"dataset.image_shape must be CHW or HWC with 3 channels, got {value!r}")


def validate_mixed_source_meta(
    *,
    spec: MiniWalleSourceSpec,
    meta: LeRobotDatasetMetadata,
    state_names: list[str],
    action_names: list[str],
    image_key: str,
    image_shape_hwc: list[int],
) -> None:
    state_feature = meta.features.get("observation.state")
    action_feature = meta.features.get(ACTION)
    if state_feature is None or action_feature is None:
        raise ValueError(f"{spec.name} must contain observation.state and action")
    if list(state_feature.get("shape", [])) != [len(state_names)]:
        raise ValueError(f"{spec.name} state must be {len(state_names)}-D, got {state_feature}")
    if list(action_feature.get("shape", [])) != [len(action_names)]:
        raise ValueError(f"{spec.name} action must be {len(action_names)}-D, got {action_feature}")
    if list(state_feature.get("names", [])) != state_names:
        raise ValueError(f"{spec.name} state names do not match {BODY_CHASSIS_PROFILE}")
    if list(action_feature.get("names", [])) != action_names:
        raise ValueError(f"{spec.name} action names do not match {BODY_CHASSIS_PROFILE}")
    if spec.mock_visual:
        if image_key in meta.features:
            raise ValueError(
                f"{spec.name} is mock_visual=true but still declares {image_key}; "
                "run build_miniwalle_exp7_body_chassis_v1_dataset.py first"
            )
        return

    image_feature = meta.features.get(image_key)
    if image_feature is None:
        raise ValueError(f"{spec.name} must contain visual feature {image_key}")
    if image_feature.get("dtype") not in {"image", "video"}:
        raise ValueError(f"{spec.name} {image_key} must be image/video, got {image_feature}")
    if list(image_feature.get("shape", [])) != image_shape_hwc:
        raise ValueError(f"{spec.name} {image_key} shape must be {image_shape_hwc}, got {image_feature}")


def pool_vector_stats(source_metas: list[LeRobotDatasetMetadata], key: str) -> dict[str, Any]:
    means = []
    stds = []
    counts = []
    mins = []
    maxes = []
    quantiles: dict[str, list[torch.Tensor]] = {name: [] for name in ["q01", "q10", "q50", "q90", "q99"]}

    for meta in source_metas:
        stat = meta.stats.get(key)
        if stat is None:
            raise ValueError(f"{meta.repo_id} is missing stats for {key}")
        mean = stat_to_tensor(stat["mean"]).reshape(-1).float()
        std = stat_to_tensor(stat["std"]).reshape(-1).float()
        count = int(stat_to_tensor(stat["count"]).reshape(-1)[0].item())
        if mean.numel() != 15 or std.numel() != 15:
            raise ValueError(f"{meta.repo_id} {key} stats must be 15-D")
        means.append(mean)
        stds.append(std)
        counts.append(count)
        mins.append(stat_to_tensor(stat["min"]).reshape(-1).float())
        maxes.append(stat_to_tensor(stat["max"]).reshape(-1).float())
        for quantile in quantiles:
            if quantile in stat:
                quantiles[quantile].append(stat_to_tensor(stat[quantile]).reshape(-1).float())

    count_tensor = torch.tensor(counts, dtype=torch.float32)
    total = float(count_tensor.sum().item())
    if total <= 0:
        raise ValueError(f"cannot pool empty stats for {key}")
    stacked_means = torch.stack(means)
    stacked_stds = torch.stack(stds)
    pooled_mean = (stacked_means * count_tensor[:, None]).sum(dim=0) / total
    pooled_var = ((stacked_stds.square() + (stacked_means - pooled_mean).square()) * count_tensor[:, None]).sum(
        dim=0
    ) / total

    out: dict[str, Any] = {
        "min": torch.stack(mins).min(dim=0).values,
        "max": torch.stack(maxes).max(dim=0).values,
        "mean": pooled_mean,
        "std": pooled_var.clamp_min(0).sqrt(),
        "count": torch.tensor([int(total)], dtype=torch.int64),
    }
    for quantile, values in quantiles.items():
        if len(values) == len(source_metas):
            stacked = torch.stack(values)
            out[quantile] = (stacked * count_tensor[:, None]).sum(dim=0) / total
    return out


def stat_to_tensor(value: Any) -> torch.Tensor:
    if isinstance(value, torch.Tensor):
        return value.detach().cpu()
    return torch.as_tensor(value)


def zero_visual_stats(frame_count: int) -> dict[str, Any]:
    zero = torch.zeros((3, 1, 1), dtype=torch.float32)
    stats = {
        "min": zero.clone(),
        "max": zero.clone(),
        "mean": zero.clone(),
        "std": zero.clone(),
        "count": torch.tensor([int(frame_count)], dtype=torch.int64),
    }
    for quantile in ["q01", "q10", "q50", "q90", "q99"]:
        stats[quantile] = zero.clone()
    return stats


def make_training_dataset(
    *,
    args: argparse.Namespace,
    cfg: Any,
    meta: LeRobotDatasetMetadata | MiniWalleMixedMetadata,
    experiment_config: dict[str, Any],
    dataset_root: Path,
) -> tuple[torch.utils.data.Dataset, Sampler[int] | None, bool, int]:
    if isinstance(meta, MiniWalleMixedMetadata):
        return make_mixed_training_dataset(args=args, cfg=cfg, meta=meta)
    return make_single_training_dataset(args=args, cfg=cfg, meta=meta, dataset_root=dataset_root)


def make_single_training_dataset(
    *,
    args: argparse.Namespace,
    cfg: Any,
    meta: LeRobotDatasetMetadata,
    dataset_root: Path,
) -> tuple[LeRobotDataset, Sampler[int] | None, bool, int]:
    delta_timestamps = resolve_delta_timestamps(cfg, meta)
    dataset = LeRobotDataset(
        args.repo_id,
        root=dataset_root,
        revision=args.revision,
        delta_timestamps=delta_timestamps,
        return_uint8=False,
    )
    sampler = None
    shuffle = True
    if args.instruction_aligned_sampling:
        sampler = InstructionAlignedSampler(dataset.meta.episodes, dataset_root=dataset_root, shuffle=True)
        shuffle = False
        print(f"instruction_aligned_sampler={json.dumps(sampler.summary(), ensure_ascii=False)}")
    train_sample_count = len(sampler) if sampler is not None else len(dataset)
    return dataset, sampler, shuffle, train_sample_count


def make_mixed_training_dataset(
    *,
    args: argparse.Namespace,
    cfg: Any,
    meta: MiniWalleMixedMetadata,
) -> tuple["MiniWalleMixedVisualDataset", "SourceWeightedRandomSampler", bool, int]:
    runtime_sources: list[MiniWalleRuntimeSource] = []
    for spec, source_meta in zip(meta.source_specs, meta.source_metas, strict=True):
        delta_timestamps = resolve_delta_timestamps(cfg, source_meta)
        dataset = LeRobotDataset(
            spec.repo_id,
            root=spec.root,
            revision=args.revision,
            delta_timestamps=delta_timestamps,
            return_uint8=False,
        )
        valid_indices = build_source_sample_indices(spec, dataset)
        runtime_sources.append(MiniWalleRuntimeSource(spec=spec, dataset=dataset, valid_indices=valid_indices))
        print(
            "mixed_source="
            + json.dumps(
                {
                    "name": spec.name,
                    "root": str(spec.root),
                    "repo_id": spec.repo_id,
                    "frames": len(dataset),
                    "samples": len(valid_indices),
                    "weight": spec.weight,
                    "mock_visual": spec.mock_visual,
                    "instruction_aligned_sampling": spec.instruction_aligned_sampling,
                },
                ensure_ascii=False,
            )
        )

    dataset = MiniWalleMixedVisualDataset(
        runtime_sources,
        image_key=meta.image_key,
        image_shape_chw=meta.image_shape_chw,
    )
    sampler = SourceWeightedRandomSampler(
        runtime_sources,
        offsets=dataset.offsets,
        source_sampling=meta.source_sampling,
        num_samples=meta.samples_per_epoch,
        seed=args.seed,
    )
    print(f"mixed_sampler={json.dumps(sampler.summary(), ensure_ascii=False)}")
    return dataset, sampler, False, len(sampler)


def build_source_sample_indices(spec: MiniWalleSourceSpec, dataset: LeRobotDataset) -> list[int]:
    if spec.instruction_aligned_sampling:
        sampler = InstructionAlignedSampler(dataset.meta.episodes, dataset_root=spec.root, shuffle=False)
        print(f"{spec.name}_instruction_aligned_sampler={json.dumps(sampler.summary(), ensure_ascii=False)}")
        return list(sampler.indices)
    return list(range(len(dataset)))


class MiniWalleMixedVisualDataset(torch.utils.data.Dataset):
    def __init__(
        self,
        sources: list[MiniWalleRuntimeSource],
        *,
        image_key: str,
        image_shape_chw: tuple[int, int, int],
    ):
        if not sources:
            raise ValueError("MiniWalleMixedVisualDataset requires at least one source")
        self.sources = sources
        self.image_key = image_key
        self.image_shape_chw = image_shape_chw
        self.black_image = torch.zeros(image_shape_chw, dtype=torch.float32)
        self.offsets: list[int] = []
        next_offset = 0
        for source in sources:
            self.offsets.append(next_offset)
            next_offset += len(source.dataset)
        self.total_len = next_offset

    def __len__(self) -> int:
        return self.total_len

    def __getitem__(self, idx: int) -> dict[str, Any]:
        source_idx = bisect_right(self.offsets, int(idx)) - 1
        if source_idx < 0 or source_idx >= len(self.sources):
            raise IndexError(idx)
        source = self.sources[source_idx]
        local_idx = int(idx) - self.offsets[source_idx]
        item = dict(source.dataset[local_idx])
        if source.spec.mock_visual:
            item[self.image_key] = self.black_image.clone()
            item.setdefault(f"{self.image_key}_is_pad", torch.zeros(1, dtype=torch.bool))
        return item


class SourceWeightedRandomSampler(Sampler[int]):
    def __init__(
        self,
        sources: list[MiniWalleRuntimeSource],
        *,
        offsets: list[int],
        source_sampling: str,
        num_samples: int | None,
        seed: int,
    ):
        if len(sources) != len(offsets):
            raise ValueError("sources and offsets must have the same length")
        if source_sampling not in {"balanced", "weighted", "proportional"}:
            raise ValueError(f"unknown source_sampling={source_sampling!r}")
        for source in sources:
            if not source.valid_indices:
                raise ValueError(f"{source.spec.name} has no valid sample indices")
        self.sources = sources
        self.offsets = offsets
        self.source_sampling = source_sampling
        if num_samples is not None and num_samples <= 0:
            raise ValueError(f"samples_per_epoch must be positive, got {num_samples}")
        self.num_samples = int(num_samples) if num_samples is not None else sum(
            len(source.valid_indices) for source in sources
        )
        weights = []
        for source in sources:
            base = len(source.valid_indices) if source_sampling == "proportional" else 1.0
            weights.append(float(base) * float(source.spec.weight))
        self.source_weights = torch.tensor(weights, dtype=torch.float32)
        self.source_weights = self.source_weights / self.source_weights.sum()
        self.generator = torch.Generator()
        self.generator.manual_seed(seed)

    def __iter__(self):
        for _ in range(self.num_samples):
            source_idx = int(torch.multinomial(self.source_weights, 1, generator=self.generator).item())
            source = self.sources[source_idx]
            index_pos = int(torch.randint(len(source.valid_indices), (1,), generator=self.generator).item())
            yield self.offsets[source_idx] + int(source.valid_indices[index_pos])

    def __len__(self) -> int:
        return self.num_samples

    def summary(self) -> dict[str, Any]:
        return {
            "source_sampling": self.source_sampling,
            "num_samples": self.num_samples,
            "source_probabilities": {
                source.spec.name: float(prob)
                for source, prob in zip(self.sources, self.source_weights.tolist(), strict=True)
            },
        }


def build_config(
    args: argparse.Namespace,
    meta: LeRobotDatasetMetadata | MiniWalleMixedMetadata,
    policy_path: Path,
    vlm_path: Path,
    device: torch.device,
):
    cfg = PreTrainedConfig.from_pretrained(policy_path, local_files_only=True)
    cfg.pretrained_path = policy_path
    cfg.device = str(device)
    cfg.vlm_model_name = str(vlm_path.resolve())
    cfg.freeze_vision_encoder = True if args.freeze_vision_encoder is None else bool(args.freeze_vision_encoder)
    cfg.train_expert_only = True if args.train_expert_only is None else bool(args.train_expert_only)
    cfg.train_state_proj = True if args.train_state_proj is None else bool(args.train_state_proj)
    cfg.load_vlm_weights = True if args.load_vlm_weights is None else bool(args.load_vlm_weights)
    if args.lr is not None:
        cfg.optimizer_lr = float(args.lr)
    if args.weight_decay is not None:
        cfg.optimizer_weight_decay = float(args.weight_decay)
    cfg.push_to_hub = False
    cfg.use_amp = False
    cfg.action_velocity_loss_weight = args.action_velocity_loss_weight
    cfg.action_velocity_huber_delta = args.action_velocity_huber_delta
    cfg.action_denorm_velocity_cap_loss_weight = args.action_denorm_velocity_cap_loss_weight
    cfg.action_denorm_velocity_cap_max_speed_scale = args.action_denorm_velocity_cap_max_speed_scale
    cfg.action_denorm_acceleration_loss_weight = args.action_denorm_acceleration_loss_weight
    cfg.action_denorm_acceleration_huber_delta = args.action_denorm_acceleration_huber_delta
    if args.chunk_size is not None:
        if args.chunk_size <= 0:
            raise ValueError(f"--chunk-size must be positive, got {args.chunk_size}")
        cfg.chunk_size = args.chunk_size
    if args.n_action_steps is not None:
        if args.n_action_steps <= 0:
            raise ValueError(f"--n-action-steps must be positive, got {args.n_action_steps}")
        cfg.n_action_steps = args.n_action_steps
    elif args.chunk_size is not None:
        cfg.n_action_steps = args.chunk_size
    if cfg.n_action_steps > cfg.chunk_size:
        raise ValueError(
            f"n_action_steps ({cfg.n_action_steps}) cannot exceed chunk_size ({cfg.chunk_size})"
        )

    features = dataset_to_policy_features(meta.features)
    cfg.output_features = {key: ft for key, ft in features.items() if ft.type is FeatureType.ACTION}
    cfg.input_features = {key: ft for key, ft in features.items() if key not in cfg.output_features}
    configure_action_denorm_smoothness(cfg, meta)
    return cfg


def configure_action_denorm_smoothness(cfg: Any, meta: LeRobotDatasetMetadata | MiniWalleMixedMetadata) -> None:
    if (
        float(getattr(cfg, "action_denorm_velocity_cap_loss_weight", 0.0) or 0.0) <= 0
        and float(getattr(cfg, "action_denorm_acceleration_loss_weight", 0.0) or 0.0) <= 0
    ):
        return

    action_stats = meta.stats.get(ACTION)
    if not action_stats or "mean" not in action_stats or "std" not in action_stats:
        raise ValueError("denorm smoothness loss requires action mean/std stats")

    action_names = action_feature_names(meta)
    if not action_names:
        raise ValueError("denorm smoothness loss requires action feature names")

    fps = float(meta.fps)
    if fps <= 0:
        raise ValueError(f"denorm smoothness loss requires positive fps, got {meta.fps}")

    speed_scale = float(getattr(cfg, "action_denorm_velocity_cap_max_speed_scale", 1.0) or 1.0)
    cfg.action_denorm_mean = tensorish_to_float_list(action_stats["mean"])
    cfg.action_denorm_std = tensorish_to_float_list(action_stats["std"])
    cfg.action_denorm_max_delta = [
        action_max_delta_per_step(name, fps=fps, speed_scale=speed_scale) for name in action_names
    ]


def action_max_delta_per_step(name: str, *, fps: float, speed_scale: float) -> float:
    if name in JOINT_SPEC_BY_NAME:
        return float(JOINT_SPEC_BY_NAME[name].max_speed) * speed_scale / fps
    if name in CHASSIS_LIMITS:
        lower, upper, _ = CHASSIS_LIMITS[name]
        return max(abs(float(lower)), abs(float(upper))) * speed_scale / fps
    raise KeyError(f"unknown action feature for denorm smoothness: {name}")


def action_feature_names(meta: LeRobotDatasetMetadata | MiniWalleMixedMetadata) -> list[str]:
    action_feature = meta.features.get(ACTION)
    names = None
    if isinstance(action_feature, dict):
        names = action_feature.get("names")
    else:
        names = getattr(action_feature, "names", None)
    if not isinstance(names, list) or not all(isinstance(name, str) for name in names):
        return []
    return names


def tensorish_to_float_list(value: Any) -> list[float]:
    if isinstance(value, torch.Tensor):
        value = value.detach().cpu().tolist()
    if hasattr(value, "tolist"):
        value = value.tolist()
    return [float(item) for item in value]


def train(
    *,
    policy: SmolVLAPolicy,
    preprocessor,
    postprocessor,
    dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    output_dir: Path,
    steps: int,
    save_freq: int,
    save_steps: set[int],
    log_freq: int,
    grad_clip_norm: float,
    tracker: "BaseTracker",
) -> None:
    step = 0
    started_at = time.perf_counter()
    while step < steps:
        for batch in dataloader:
            step += 1
            batch = preprocessor(batch)
            loss, info = policy(batch)
            if not torch.isfinite(loss):
                raise RuntimeError(f"non-finite loss at step {step}: {float(loss.detach().cpu())}")

            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(policy.parameters(), grad_clip_norm)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)

            if step == 1 or step % log_freq == 0:
                elapsed_s = time.perf_counter() - started_at
                lr = optimizer.param_groups[0]["lr"]
                print(
                    f"step={step} loss={float(loss.detach().cpu()):.6f} "
                    f"grad_norm={float(grad_norm):.4f} lr={lr:.3e} elapsed_s={elapsed_s:.1f}"
                )
                if info:
                    print(f"  info={json.dumps(sanitize_info(info), ensure_ascii=False)}")
                tracker.log(
                    step,
                    build_train_metrics(
                        step=step,
                        loss=loss,
                        grad_norm=grad_norm,
                        lr=lr,
                        elapsed_s=elapsed_s,
                        info=info,
                    ),
                )

            is_save_freq_step = save_freq > 0 and step % save_freq == 0
            is_explicit_save_step = step in save_steps
            if is_save_freq_step or is_explicit_save_step:
                save_artifacts(
                    output_dir=output_dir,
                    step=step,
                    total_steps=steps,
                    policy=policy,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    preprocessor=preprocessor,
                    postprocessor=postprocessor,
                    checkpoint=True,
                )

            if step >= steps:
                break

    save_artifacts(
        output_dir=output_dir,
        step=step,
        total_steps=steps,
        policy=policy,
        optimizer=optimizer,
        scheduler=scheduler,
        preprocessor=preprocessor,
        postprocessor=postprocessor,
        checkpoint=False,
    )
    print(f"finished steps={step} output_dir={output_dir}")


class BaseTracker:
    def log(self, step: int, metrics: dict[str, float | int]) -> None:
        return None

    def finish(self) -> None:
        return None


class WandBTracker(BaseTracker):
    def __init__(self, wandb_module: Any):
        self.wandb = wandb_module

    def log(self, step: int, metrics: dict[str, float | int]) -> None:
        if metrics:
            self.wandb.log(metrics, step=step)

    def finish(self) -> None:
        self.wandb.finish()


def init_tracker(
    args: argparse.Namespace,
    cfg: Any,
    meta: LeRobotDatasetMetadata | MiniWalleMixedMetadata,
    output_dir: Path,
) -> BaseTracker:
    experiment_config = load_experiment_config(args.config)
    tracking = dict(experiment_config.get("tracking") or {})
    if args.wandb_enabled is not None:
        tracking["enabled"] = bool(args.wandb_enabled)
        tracking["backend"] = "wandb"
    if args.wandb_mode is not None:
        tracking["mode"] = args.wandb_mode
    if args.wandb_project is not None:
        tracking["project"] = args.wandb_project

    if not bool(tracking.get("enabled", False)):
        return BaseTracker()
    backend = tracking.get("backend", "wandb")
    if backend != "wandb":
        print(f"tracking backend {backend!r} is not supported; using no-op tracker")
        return BaseTracker()

    try:
        import wandb
    except Exception as exc:  # pragma: no cover - depends on optional package
        print(f"wandb import failed; using no-op tracker: {type(exc).__name__}: {exc}")
        return BaseTracker()

    run_config = build_tracker_config(args, cfg, meta, experiment_config)
    wandb_state_dir = output_dir / "wandb"
    wandb_state_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("WANDB_DIR", str(wandb_state_dir))
    os.environ.setdefault("WANDB_CACHE_DIR", str(wandb_state_dir / "cache"))
    os.environ.setdefault("WANDB_CONFIG_DIR", str(wandb_state_dir / "config"))
    try:
        wandb.init(
            project=tracking.get("project") or "miniwalle-smolvla",
            entity=tracking.get("entity"),
            name=tracking.get("name") or Path(args.output_dir).name,
            tags=tracking.get("tags") or None,
            mode=tracking.get("mode") or "offline",
            dir=str(wandb_state_dir),
            config=sanitize_for_json(run_config),
        )
    except Exception as exc:  # pragma: no cover - depends on wandb runtime state
        print(f"wandb init failed; using no-op tracker: {type(exc).__name__}: {exc}")
        return BaseTracker()
    return WandBTracker(wandb)


def build_tracker_config(
    args: argparse.Namespace,
    cfg: Any,
    meta: LeRobotDatasetMetadata | MiniWalleMixedMetadata,
    experiment_config: dict[str, Any],
) -> dict[str, Any]:
    return {
        "args": vars(args),
        "experiment_config": experiment_config,
        "dataset": dataset_payload(args, meta),
        "policy": {
            "type": cfg.type,
            "chunk_size": cfg.chunk_size,
            "n_action_steps": cfg.n_action_steps,
            "freeze_vision_encoder": cfg.freeze_vision_encoder,
            "train_expert_only": cfg.train_expert_only,
            "train_state_proj": cfg.train_state_proj,
            "load_vlm_weights": cfg.load_vlm_weights,
            "action_velocity_loss_weight": getattr(cfg, "action_velocity_loss_weight", 0.0),
            "action_velocity_huber_delta": getattr(cfg, "action_velocity_huber_delta", 1.0),
            "action_denorm_velocity_cap_loss_weight": getattr(
                cfg, "action_denorm_velocity_cap_loss_weight", 0.0
            ),
            "action_denorm_velocity_cap_max_speed_scale": getattr(
                cfg, "action_denorm_velocity_cap_max_speed_scale", 1.0
            ),
            "action_denorm_acceleration_loss_weight": getattr(
                cfg, "action_denorm_acceleration_loss_weight", 0.0
            ),
            "action_denorm_acceleration_huber_delta": getattr(
                cfg, "action_denorm_acceleration_huber_delta", 1.0
            ),
        },
        "train": {
            "batch_size": args.batch_size,
            "epochs": args.epochs,
            "train_samples": getattr(args, "train_samples", None),
            "steps": args.steps,
            "steps_per_epoch": getattr(args, "steps_per_epoch", None),
            "save_freq": args.save_freq,
            "save_steps": args.save_steps,
            "resolved_save_steps": getattr(args, "resolved_save_steps", []),
            "log_freq": args.log_freq,
            "num_workers": args.num_workers,
            "seed": args.seed,
            "device": args.device,
        },
    }


def build_train_metrics(
    *,
    step: int,
    loss: torch.Tensor,
    grad_norm: torch.Tensor,
    lr: float,
    elapsed_s: float,
    info: dict[str, Any],
) -> dict[str, float | int]:
    metrics: dict[str, float | int] = {
        "train/step": int(step),
        "train/loss": float(loss.detach().cpu()),
        "train/grad_norm": float(grad_norm.detach().cpu()) if isinstance(grad_norm, torch.Tensor) else float(grad_norm),
        "train/lr": float(lr),
        "train/elapsed_s": float(elapsed_s),
    }
    for key, value in sanitize_info(info).items():
        if isinstance(value, bool):
            metrics[f"policy/{key}"] = int(value)
        elif isinstance(value, (int, float)) and math.isfinite(float(value)):
            prefix = "loss" if "loss" in key else "policy"
            metrics[f"{prefix}/{key}"] = float(value)
    return metrics


def sanitize_for_json(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): sanitize_for_json(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [sanitize_for_json(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, torch.Tensor):
        if value.numel() == 1:
            return float(value.detach().cpu())
        return list(value.shape)
    if isinstance(value, float):
        return value if math.isfinite(value) else str(value)
    return value


def make_scheduler(
    optimizer: torch.optim.Optimizer,
    cfg: Any,
    steps: int,
) -> torch.optim.lr_scheduler.LRScheduler:
    peak_lr = cfg.optimizer_lr
    decay_lr = cfg.scheduler_decay_lr
    warmup_steps = min(max(0, cfg.scheduler_warmup_steps), max(1, steps))
    decay_steps = max(1, min(cfg.scheduler_decay_steps, steps))
    min_ratio = decay_lr / peak_lr if peak_lr > 0 else 0.0

    def lr_lambda(current_step: int) -> float:
        if warmup_steps > 0 and current_step < warmup_steps:
            return max(1e-8, (current_step + 1) / warmup_steps)
        progress = (current_step - warmup_steps) / max(1, decay_steps - warmup_steps)
        progress = min(1.0, max(0.0, progress))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_ratio + (1.0 - min_ratio) * cosine

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def parse_save_steps(value: str) -> set[int]:
    if not value.strip():
        return set()
    save_steps: set[int] = set()
    for raw_item in value.split(","):
        item = raw_item.strip()
        if not item:
            continue
        step = int(item)
        if step <= 0:
            raise ValueError(f"--save-steps values must be positive, got {step}")
        save_steps.add(step)
    return save_steps


def resolve_training_schedule(
    args: argparse.Namespace,
    train_sample_count: int,
) -> tuple[int, int | None, set[int]]:
    if args.batch_size <= 0:
        raise ValueError(f"--batch-size must be positive, got {args.batch_size}")
    if args.epochs is None:
        if args.steps <= 0:
            raise ValueError(f"--steps must be positive, got {args.steps}")
        return int(args.steps), None, set()

    if args.epochs <= 0:
        raise ValueError(f"--epochs must be positive, got {args.epochs}")
    if train_sample_count <= 0:
        raise ValueError("cannot resolve epoch schedule for an empty dataset/sampler")

    steps_per_epoch = math.ceil(train_sample_count / args.batch_size)
    steps = steps_per_epoch * args.epochs
    epoch_save_steps = {steps_per_epoch * epoch for epoch in range(1, args.epochs + 1)}
    return steps, steps_per_epoch, epoch_save_steps


def print_training_schedule(args: argparse.Namespace) -> None:
    print("== Training Schedule ==")
    print(
        f"train_samples={args.train_samples} batch_size={args.batch_size} "
        f"epochs={args.epochs} steps={args.steps}"
    )
    if args.steps_per_epoch is not None:
        print(f"steps_per_epoch={args.steps_per_epoch}")
    if args.resolved_save_steps:
        print(f"save_steps={args.resolved_save_steps}")


def update_last_checkpoint_compatible(checkpoint_dir: Path) -> None:
    """Update checkpoints/last, using a directory copy when symlinks are blocked.

    Windows often requires elevated privileges for directory symlinks. LeRobot's
    checkpoint loader can read a real directory at checkpoints/last too, so local
    training falls back to copying the just-saved checkpoint.
    """

    last_checkpoint_dir = checkpoint_dir.parent / "last"
    if last_checkpoint_dir.exists() or last_checkpoint_dir.is_symlink():
        if last_checkpoint_dir.is_symlink() or last_checkpoint_dir.is_file():
            last_checkpoint_dir.unlink()
        else:
            shutil.rmtree(last_checkpoint_dir)

    relative_target = checkpoint_dir.relative_to(checkpoint_dir.parent)
    try:
        last_checkpoint_dir.symlink_to(relative_target)
    except OSError as exc:
        shutil.copytree(checkpoint_dir, last_checkpoint_dir)
        marker = {
            "target": str(relative_target),
            "fallback": "copytree",
            "reason": f"{type(exc).__name__}: {exc}",
        }
        with (last_checkpoint_dir / "last_checkpoint_fallback.json").open("w", encoding="utf-8") as f:
            json.dump(marker, f, ensure_ascii=False, indent=2)


def save_artifacts(
    *,
    output_dir: Path,
    step: int,
    total_steps: int,
    policy: SmolVLAPolicy,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    preprocessor,
    postprocessor,
    checkpoint: bool,
) -> None:
    if checkpoint:
        checkpoint_dir = get_step_checkpoint_dir(output_dir, total_steps, step)
        pretrained_dir = checkpoint_dir / PRETRAINED_MODEL_DIR
        pretrained_dir.mkdir(parents=True, exist_ok=True)
        policy.save_pretrained(pretrained_dir)
        preprocessor.save_pretrained(pretrained_dir)
        postprocessor.save_pretrained(pretrained_dir)
        save_training_state(checkpoint_dir, step, optimizer, scheduler)
        update_last_checkpoint_compatible(checkpoint_dir)
        print(f"saved_checkpoint={checkpoint_dir}")
    else:
        pretrained_dir = output_dir / PRETRAINED_MODEL_DIR
        pretrained_dir.mkdir(parents=True, exist_ok=True)
        policy.save_pretrained(pretrained_dir)
        preprocessor.save_pretrained(pretrained_dir)
        postprocessor.save_pretrained(pretrained_dir)
        save_training_state(output_dir, step, optimizer, scheduler)


def print_dataset_summary(meta: LeRobotDatasetMetadata | MiniWalleMixedMetadata, cfg: Any) -> None:
    print("== Dataset ==")
    print(f"episodes={meta.total_episodes} frames={meta.total_frames} fps={meta.fps}")
    if isinstance(meta, MiniWalleMixedMetadata):
        print(
            f"mixed_repo_id={meta.repo_id} image_key={meta.image_key} "
            f"image_shape_chw={meta.image_shape_chw} source_sampling={meta.source_sampling}"
        )
        for spec, source_meta in zip(meta.source_specs, meta.source_metas, strict=True):
            print(
                f"  source={spec.name} episodes={source_meta.total_episodes} "
                f"frames={source_meta.total_frames} mock_visual={spec.mock_visual} weight={spec.weight}"
            )
    print(f"input_features={cfg.input_features}")
    print(f"output_features={cfg.output_features}")


def print_trainable_summary(policy: SmolVLAPolicy, *, print_names: bool) -> None:
    trainable = [(name, p.numel()) for name, p in policy.named_parameters() if p.requires_grad]
    frozen = sum(p.numel() for p in policy.parameters() if not p.requires_grad)
    trainable_count = sum(count for _, count in trainable)
    total = frozen + trainable_count
    print("== Trainable Parameters ==")
    print(f"trainable={trainable_count} total={total} ratio={trainable_count / max(1, total):.6f}")
    prefixes = ("model.state_proj", "model.action_in_proj", "model.action_out_proj", "model.action_time")
    expected = {prefix: any(name.startswith(prefix) for name, _ in trainable) for prefix in prefixes}
    expected["model.vlm_with_expert.lm_expert"] = any(
        name.startswith("model.vlm_with_expert.lm_expert") for name, _ in trainable
    )
    expected["model.vlm_with_expert.vlm"] = any(
        name.startswith("model.vlm_with_expert.vlm") for name, _ in trainable
    )
    print(f"trainable_groups={json.dumps(expected, ensure_ascii=False)}")
    if print_names:
        for name, count in trainable:
            print(f"{name} {count}")


def save_run_config(
    output_dir: Path,
    args: argparse.Namespace,
    cfg: Any,
    meta: LeRobotDatasetMetadata | MiniWalleMixedMetadata,
) -> None:
    payload = {
        "args": vars(args),
        "experiment_config": load_experiment_config(args.config),
        "dataset": dataset_payload(args, meta),
        "policy": {
            "type": cfg.type,
            "vlm_model_name": cfg.vlm_model_name,
            "chunk_size": cfg.chunk_size,
            "n_action_steps": cfg.n_action_steps,
            "freeze_vision_encoder": cfg.freeze_vision_encoder,
            "train_expert_only": cfg.train_expert_only,
            "train_state_proj": cfg.train_state_proj,
            "load_vlm_weights": cfg.load_vlm_weights,
            "action_velocity_loss_weight": getattr(cfg, "action_velocity_loss_weight", 0.0),
            "action_velocity_huber_delta": getattr(cfg, "action_velocity_huber_delta", 1.0),
            "action_denorm_velocity_cap_loss_weight": getattr(
                cfg, "action_denorm_velocity_cap_loss_weight", 0.0
            ),
            "action_denorm_velocity_cap_max_speed_scale": getattr(
                cfg, "action_denorm_velocity_cap_max_speed_scale", 1.0
            ),
            "action_denorm_acceleration_loss_weight": getattr(
                cfg, "action_denorm_acceleration_loss_weight", 0.0
            ),
            "action_denorm_acceleration_huber_delta": getattr(
                cfg, "action_denorm_acceleration_huber_delta", 1.0
            ),
        },
        "train": {
            "batch_size": args.batch_size,
            "epochs": args.epochs,
            "train_samples": getattr(args, "train_samples", None),
            "steps": args.steps,
            "steps_per_epoch": getattr(args, "steps_per_epoch", None),
            "save_freq": args.save_freq,
            "save_steps": args.save_steps,
            "resolved_save_steps": getattr(args, "resolved_save_steps", []),
            "log_freq": args.log_freq,
            "num_workers": args.num_workers,
            "seed": args.seed,
            "device": args.device,
        },
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "miniwalle_train_config.json").open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


def dataset_payload(
    args: argparse.Namespace,
    meta: LeRobotDatasetMetadata | MiniWalleMixedMetadata,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "repo_id": getattr(meta, "repo_id", args.repo_id),
        "root": str(getattr(meta, "root", None) or args.dataset_root),
        "episodes": int(meta.total_episodes),
        "frames": int(meta.total_frames),
        "tasks": int(meta.total_tasks),
        "fps": int(meta.fps),
    }
    if isinstance(meta, MiniWalleMixedMetadata):
        payload["root"] = None
        payload.update(
            {
                "type": "miniwalle_mixed_visual",
                "image_key": meta.image_key,
                "image_shape_chw": list(meta.image_shape_chw),
                "source_sampling": meta.source_sampling,
                "samples_per_epoch": meta.samples_per_epoch,
                "sources": [
                    {
                        "name": spec.name,
                        "root": str(spec.root),
                        "repo_id": spec.repo_id,
                        "episodes": int(source_meta.total_episodes),
                        "frames": int(source_meta.total_frames),
                        "tasks": int(source_meta.total_tasks),
                        "weight": float(spec.weight),
                        "mock_visual": bool(spec.mock_visual),
                        "instruction_aligned_sampling": bool(spec.instruction_aligned_sampling),
                    }
                    for spec, source_meta in zip(meta.source_specs, meta.source_metas, strict=True)
                ],
            }
        )
    return payload


def sanitize_info(info: dict[str, Any]) -> dict[str, Any]:
    out = {}
    for key, value in info.items():
        if isinstance(value, torch.Tensor):
            if value.numel() == 1:
                out[key] = float(value.detach().cpu())
            else:
                out[key] = list(value.shape)
        elif isinstance(value, float):
            out[key] = value if math.isfinite(value) else str(value)
        else:
            out[key] = value
    return out


def set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


if __name__ == "__main__":
    main()
