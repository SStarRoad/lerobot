#!/usr/bin/env python3
"""Train the MiniWalle text-to-motion SmolVLA baseline on an action-only LeRobot dataset.

The source Parquet dataset intentionally contains only 13-D actions and task text. This entry
point derives two model inputs at read time without mutating the dataset:

* ``observation.state`` is the previous action frame.
* ``observation.images.context`` is a constant black image.

The previous frame is requested together with the future action chunk through LeRobot's native
``delta_timestamps`` mechanism. Episode-boundary padding remains visible through
``action_is_pad`` and is excluded from SmolVLA's loss.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import platform
import random
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any


SCRIPT_PATH = Path(__file__).resolve()
REPO_ROOT = SCRIPT_PATH.parents[3]
DEFAULT_CONFIG = (
    REPO_ROOT
    / "walle/experiments/motion_generation/"
    "MG-E009_smolvla_walle-retarget-v001_baseline/experiment.yaml"
)

# Keep cache writes away from a read-only home directory in sandboxed and batch environments.
os.environ.setdefault("HF_DATASETS_CACHE", "/tmp/walle_lerobot_hf_datasets")
os.environ.setdefault("HF_HOME", "/tmp/walle_lerobot_hf_home")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

for import_root in (REPO_ROOT / "src", REPO_ROOT):
    if str(import_root) not in sys.path:
        sys.path.insert(0, str(import_root))

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader, Dataset

from lerobot.configs import FeatureType, PolicyFeature
from lerobot.datasets.lerobot_dataset import LeRobotDataset, LeRobotDatasetMetadata
from lerobot.utils.constants import ACTION, OBS_STATE, PRETRAINED_MODEL_DIR
from lerobot.utils.feature_utils import dataset_to_policy_features


EXPERIMENT_ID_PATTERN = re.compile(r"^(MG|HV)-E\d{3}$")
RUN_ID_PATTERN = re.compile(r"^(MG|HV)-E\d{3}-R\d{2}-s\d+$")


class ActionOnlyBaselineDataset(Dataset):
    """Add a previous-action state proxy and a constant image to a LeRobot sample."""

    def __init__(
        self,
        source: LeRobotDataset,
        *,
        chunk_size: int,
        action_dim: int,
        image_key: str,
        image_shape: tuple[int, int, int],
    ) -> None:
        self.source = source
        self.chunk_size = chunk_size
        self.action_dim = action_dim
        self.image_key = image_key
        self.black_image = torch.zeros(image_shape, dtype=torch.float32)

    def __len__(self) -> int:
        return len(self.source)

    def __getitem__(self, index: int) -> dict[str, Any]:
        item = dict(self.source[index])
        sequence = torch.as_tensor(item[ACTION], dtype=torch.float32)
        expected_shape = (self.chunk_size + 1, self.action_dim)
        if tuple(sequence.shape) != expected_shape:
            raise ValueError(
                f"sample {index}: action window shape={tuple(sequence.shape)}, expected={expected_shape}"
            )

        action_is_pad = torch.as_tensor(
            item.get("action_is_pad", torch.zeros(self.chunk_size + 1)), dtype=torch.bool
        )
        if tuple(action_is_pad.shape) != (self.chunk_size + 1,):
            raise ValueError(
                f"sample {index}: action_is_pad shape={tuple(action_is_pad.shape)}, "
                f"expected={(self.chunk_size + 1,)}"
            )

        item[OBS_STATE] = sequence[0].clone()
        item[ACTION] = sequence[1:].clone()
        item["action_is_pad"] = action_is_pad[1:].clone()
        item[self.image_key] = self.black_image.clone()
        return item


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument(
        "--validate-only",
        action="store_true",
        help="Validate metadata and one wrapped sample without loading SmolVLA.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Load the model and run one forward pass without writing artifacts.",
    )
    parser.add_argument("--steps", type=int, default=None, help="Override train.steps.")
    parser.add_argument("--device", default=None, help="Override train.device.")
    parser.add_argument("--output-dir", type=Path, default=None, help="Override run.output_dir.")
    parser.add_argument(
        "--wandb",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Override tracking.enabled.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config_path = resolve_path(args.config)
    config = load_yaml(config_path)
    validate_experiment_identity(config)

    dataset_cfg = require_mapping(config, "dataset")
    policy_cfg = require_mapping(config, "policy")
    train_cfg = require_mapping(config, "train")
    run_cfg = require_mapping(config, "run")

    seed = require_int(run_cfg, "seed", minimum=0)
    set_seed(seed)

    device_name = str(args.device or require_value(train_cfg, "device"))
    steps = int(args.steps if args.steps is not None else require_int(train_cfg, "steps", minimum=1))
    output_dir = resolve_path(args.output_dir or Path(str(require_value(run_cfg, "output_dir"))))

    dataset_root = resolve_path(Path(str(require_value(dataset_cfg, "root"))))
    repo_id = str(require_value(dataset_cfg, "repo_id"))
    split = str(require_value(dataset_cfg, "split"))
    if str(require_value(dataset_cfg, "state_proxy")) != "previous_action":
        raise ValueError("This baseline requires dataset.state_proxy=previous_action")

    chunk_size = require_int(policy_cfg, "chunk_size", minimum=1)
    n_action_steps = require_int(policy_cfg, "n_action_steps", minimum=1)
    if n_action_steps > chunk_size:
        raise ValueError("policy.n_action_steps cannot exceed policy.chunk_size")
    image_key = str(require_value(policy_cfg, "image_key"))
    image_shape = parse_image_shape(require_value(policy_cfg, "image_shape"))

    metadata = LeRobotDatasetMetadata(repo_id, root=dataset_root)
    action_dim, action_names = validate_dataset(metadata, dataset_cfg)
    episode_ids = split_episode_ids(metadata, split)
    source_dataset = make_source_dataset(
        root=dataset_root,
        repo_id=repo_id,
        episode_ids=episode_ids,
        fps=metadata.fps,
        chunk_size=chunk_size,
    )
    dataset = ActionOnlyBaselineDataset(
        source_dataset,
        chunk_size=chunk_size,
        action_dim=action_dim,
        image_key=image_key,
        image_shape=image_shape,
    )
    print_dataset_summary(
        metadata=metadata,
        split=split,
        episode_count=len(episode_ids),
        sample_count=len(dataset),
        action_names=action_names,
        chunk_size=chunk_size,
        n_action_steps=n_action_steps,
    )
    validate_wrapped_sample(dataset, image_key=image_key, image_shape=image_shape)
    if args.validate_only:
        print("validation=ok; model was not loaded")
        return

    if device_name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            "train.device=cuda, but CUDA is not exposed in this runtime. "
            "This does not mean PyTorch is missing."
        )
    device = torch.device(device_name)

    # Import policy dependencies lazily so --validate-only only needs the dataset environment.
    from lerobot.common.train_utils import (
        get_step_checkpoint_dir,
        save_training_state,
        update_last_checkpoint,
    )
    from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
    from lerobot.policies.smolvla.processor_smolvla import make_smolvla_pre_post_processors

    pretrained_path = resolve_path(Path(str(require_value(policy_cfg, "pretrained_path"))))
    vlm_path = resolve_path(Path(str(require_value(policy_cfg, "vlm_path"))))
    require_model_directory(pretrained_path, "policy.pretrained_path")
    require_model_directory(vlm_path, "policy.vlm_path")

    smolvla_config = build_smolvla_config(
        SmolVLAConfig=SmolVLAConfig,
        policy_cfg=policy_cfg,
        train_cfg=train_cfg,
        metadata=metadata,
        pretrained_path=pretrained_path,
        vlm_path=vlm_path,
        device=device,
        image_key=image_key,
        image_shape=image_shape,
        action_dim=action_dim,
        chunk_size=chunk_size,
        n_action_steps=n_action_steps,
    )
    stats = make_model_stats(metadata)
    preprocessor, postprocessor = make_smolvla_pre_post_processors(smolvla_config, stats)
    policy = SmolVLAPolicy.from_pretrained(
        pretrained_path,
        config=smolvla_config,
        local_files_only=True,
        strict=False,
    )
    policy.to(device)
    policy.train()

    batch_size = require_int(train_cfg, "batch_size", minimum=1)
    num_workers = require_int(train_cfg, "num_workers", minimum=0)
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
        drop_last=True,
        persistent_workers=num_workers > 0,
        generator=torch.Generator().manual_seed(seed),
    )

    learning_rate = require_float(train_cfg, "learning_rate", minimum=0.0, exclusive=True)
    weight_decay = require_float(train_cfg, "weight_decay", minimum=0.0)
    optimizer = torch.optim.AdamW(
        (parameter for parameter in policy.parameters() if parameter.requires_grad),
        lr=learning_rate,
        betas=tuple(smolvla_config.optimizer_betas),
        eps=float(smolvla_config.optimizer_eps),
        weight_decay=weight_decay,
    )
    scheduler = make_scheduler(
        optimizer,
        total_steps=steps,
        warmup_steps=require_int(train_cfg, "warmup_steps", minimum=0),
        peak_lr=learning_rate,
        decay_lr=require_float(train_cfg, "decay_learning_rate", minimum=0.0),
    )
    grad_clip_norm = require_float(train_cfg, "grad_clip_norm", minimum=0.0, exclusive=True)
    save_steps = parse_save_steps(require_value(train_cfg, "save_steps"), total_steps=steps)
    log_every = require_int(train_cfg, "log_every", minimum=1)

    print_model_summary(policy, smolvla_config, steps=steps, batch_size=batch_size)
    first_batch = next(iter(dataloader))
    first_batch = preprocessor(first_batch)
    with torch.no_grad():
        dry_loss, dry_info = policy(first_batch)
    print(f"initial_forward_loss={float(dry_loss.detach().cpu()):.6f}")
    print(f"initial_forward_info={json.dumps(numeric_metrics(dry_info), ensure_ascii=False)}")
    if args.dry_run:
        print("dry_run=ok; no artifacts were written")
        return

    ensure_new_output_dir(output_dir)
    save_run_metadata(
        output_dir=output_dir,
        config=config,
        config_path=config_path,
        dataset_root=dataset_root,
        metadata=metadata,
        device=device,
        steps=steps,
    )
    tracker = init_tracker(config, args=args, output_dir=output_dir)

    data_iterator = iter(dataloader)
    window_started = time.monotonic()
    window_loss = 0.0
    window_steps = 0
    for step in range(1, steps + 1):
        try:
            batch = next(data_iterator)
        except StopIteration:
            data_iterator = iter(dataloader)
            batch = next(data_iterator)

        batch = preprocessor(batch)
        loss, info = policy(batch)
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(policy.parameters(), grad_clip_norm)
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad(set_to_none=True)

        loss_value = float(loss.detach().cpu())
        window_loss += loss_value
        window_steps += 1
        metrics = {
            "train/loss": loss_value,
            "train/lr": float(optimizer.param_groups[0]["lr"]),
            "train/grad_norm": float(torch.as_tensor(grad_norm).detach().cpu()),
            **{f"train/{key}": value for key, value in numeric_metrics(info).items()},
        }
        if tracker is not None:
            tracker.log(metrics, step=step)

        if step % log_every == 0 or step == 1:
            elapsed = max(time.monotonic() - window_started, 1e-9)
            steps_per_second = window_steps / elapsed
            eta_seconds = (steps - step) / max(steps_per_second, 1e-9)
            mean_loss = window_loss / window_steps
            print(
                f"step={step}/{steps} loss={mean_loss:.6f} "
                f"lr={optimizer.param_groups[0]['lr']:.3e} "
                f"steps_per_s={steps_per_second:.3f} eta={format_duration(eta_seconds)}",
                flush=True,
            )
            window_started = time.monotonic()
            window_loss = 0.0
            window_steps = 0

        if step in save_steps:
            checkpoint_dir = get_step_checkpoint_dir(output_dir, steps, step)
            save_checkpoint(
                checkpoint_dir=checkpoint_dir,
                step=step,
                policy=policy,
                optimizer=optimizer,
                scheduler=scheduler,
                preprocessor=preprocessor,
                postprocessor=postprocessor,
                update_last_checkpoint=update_last_checkpoint,
                save_training_state=save_training_state,
            )

    if tracker is not None:
        tracker.finish()
    print(f"training=complete output={output_dir}")


def load_yaml(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(path)
    payload = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(payload, dict):
        raise ValueError(f"{path} must contain a YAML mapping")
    return payload


def resolve_path(path: Path) -> Path:
    path = path.expanduser()
    if not path.is_absolute():
        path = REPO_ROOT / path
    return path.resolve()


def require_mapping(config: dict[str, Any], key: str) -> dict[str, Any]:
    value = config.get(key)
    if not isinstance(value, dict):
        raise ValueError(f"config.{key} must be a mapping")
    return value


def require_value(config: dict[str, Any], key: str) -> Any:
    value = config.get(key)
    if value is None or value == "":
        raise ValueError(f"missing required config value: {key}")
    return value


def require_int(config: dict[str, Any], key: str, *, minimum: int) -> int:
    value = require_value(config, key)
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{key} must be an integer >= {minimum}, got {value!r}")
    return value


def require_float(
    config: dict[str, Any], key: str, *, minimum: float, exclusive: bool = False
) -> float:
    value = require_value(config, key)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{key} must be numeric, got {value!r}")
    number = float(value)
    if (exclusive and number <= minimum) or (not exclusive and number < minimum):
        operator = ">" if exclusive else ">="
        raise ValueError(f"{key} must be {operator} {minimum}, got {number}")
    return number


def validate_experiment_identity(config: dict[str, Any]) -> None:
    experiment = require_mapping(config, "experiment")
    run = require_mapping(config, "run")
    experiment_id = str(require_value(experiment, "id"))
    run_id = str(require_value(run, "id"))
    if not EXPERIMENT_ID_PATTERN.fullmatch(experiment_id):
        raise ValueError(f"invalid experiment.id: {experiment_id!r}")
    if not RUN_ID_PATTERN.fullmatch(run_id) or not run_id.startswith(f"{experiment_id}-"):
        raise ValueError(f"run.id {run_id!r} does not belong to {experiment_id}")


def parse_image_shape(value: Any) -> tuple[int, int, int]:
    if not isinstance(value, list) or len(value) != 3:
        raise ValueError("policy.image_shape must be [C, H, W]")
    shape = tuple(int(item) for item in value)
    if shape[0] != 3 or any(item <= 0 for item in shape):
        raise ValueError(f"policy.image_shape must be positive CHW with C=3, got {shape}")
    return shape


def validate_dataset(
    metadata: LeRobotDatasetMetadata, dataset_cfg: dict[str, Any]
) -> tuple[int, list[str]]:
    action_feature = metadata.features.get(ACTION)
    if not isinstance(action_feature, dict):
        raise ValueError("dataset is missing the action feature")
    shape = action_feature.get("shape")
    names = action_feature.get("names")
    if not isinstance(shape, (list, tuple)) or len(shape) != 1:
        raise ValueError(f"action must be a vector, got shape={shape!r}")
    if not isinstance(names, list) or not all(isinstance(name, str) for name in names):
        raise ValueError("action feature must define channel names")
    action_dim = int(shape[0])
    if action_dim != len(names):
        raise ValueError(f"action shape {action_dim} does not match {len(names)} names")
    expected_names = require_value(dataset_cfg, "expected_action_names")
    if not isinstance(expected_names, list) or names != expected_names:
        raise ValueError(f"action names do not match config: dataset={names}, config={expected_names}")
    if metadata.fps <= 0:
        raise ValueError(f"dataset fps must be positive, got {metadata.fps}")
    return action_dim, names


def split_episode_ids(metadata: LeRobotDatasetMetadata, split: str) -> list[int]:
    split_range = metadata.info.splits.get(split)
    if not isinstance(split_range, str) or ":" not in split_range:
        raise ValueError(f"dataset does not define a simple range for split={split!r}")
    start_text, end_text = split_range.split(":", maxsplit=1)
    start, end = int(start_text), int(end_text)
    if not (0 <= start < end <= metadata.total_episodes):
        raise ValueError(f"invalid split range {split}={split_range!r}")
    return list(range(start, end))


def make_source_dataset(
    *, root: Path, repo_id: str, episode_ids: list[int], fps: int, chunk_size: int
) -> LeRobotDataset:
    # One previous frame followed by current + future targets.
    delta_timestamps = {
        ACTION: [round((offset - 1) / fps, 9) for offset in range(chunk_size + 1)]
    }
    return LeRobotDataset(
        repo_id,
        root=root,
        episodes=episode_ids,
        delta_timestamps=delta_timestamps,
    )


def validate_wrapped_sample(
    dataset: ActionOnlyBaselineDataset, *, image_key: str, image_shape: tuple[int, int, int]
) -> None:
    sample = dataset[0]
    expected = {
        OBS_STATE: (dataset.action_dim,),
        ACTION: (dataset.chunk_size, dataset.action_dim),
        "action_is_pad": (dataset.chunk_size,),
        image_key: image_shape,
    }
    for key, shape in expected.items():
        value = sample.get(key)
        if not isinstance(value, torch.Tensor) or tuple(value.shape) != shape:
            raise ValueError(f"wrapped sample {key} shape={getattr(value, 'shape', None)}, expected={shape}")
    if not isinstance(sample.get("task"), str) or not sample["task"].strip():
        raise ValueError("wrapped sample is missing non-empty task text")
    print(
        "wrapped_sample="
        + json.dumps(
            {
                "task": sample["task"],
                "state_shape": list(sample[OBS_STATE].shape),
                "action_shape": list(sample[ACTION].shape),
                "image_shape": list(sample[image_key].shape),
                "padded_targets": int(sample["action_is_pad"].sum()),
            },
            ensure_ascii=False,
        )
    )


def build_smolvla_config(
    *,
    SmolVLAConfig: Any,
    policy_cfg: dict[str, Any],
    train_cfg: dict[str, Any],
    metadata: LeRobotDatasetMetadata,
    pretrained_path: Path,
    vlm_path: Path,
    device: torch.device,
    image_key: str,
    image_shape: tuple[int, int, int],
    action_dim: int,
    chunk_size: int,
    n_action_steps: int,
) -> Any:
    config = SmolVLAConfig.from_pretrained(pretrained_path, local_files_only=True)
    action_feature = dataset_to_policy_features(metadata.features)[ACTION]
    config.pretrained_path = pretrained_path
    config.device = str(device)
    config.vlm_model_name = str(vlm_path)
    config.push_to_hub = False
    config.n_obs_steps = require_int(policy_cfg, "n_obs_steps", minimum=1)
    config.chunk_size = chunk_size
    config.n_action_steps = n_action_steps
    config.freeze_vision_encoder = bool(require_value(policy_cfg, "freeze_vision_encoder"))
    config.train_expert_only = bool(require_value(policy_cfg, "train_expert_only"))
    config.train_state_proj = bool(require_value(policy_cfg, "train_state_proj"))
    config.load_vlm_weights = bool(require_value(policy_cfg, "load_vlm_weights"))
    config.optimizer_lr = require_float(train_cfg, "learning_rate", minimum=0.0, exclusive=True)
    config.optimizer_weight_decay = require_float(train_cfg, "weight_decay", minimum=0.0)
    config.input_features = {
        OBS_STATE: PolicyFeature(type=FeatureType.STATE, shape=(action_dim,)),
        image_key: PolicyFeature(type=FeatureType.VISUAL, shape=image_shape),
    }
    config.output_features = {ACTION: action_feature}
    if action_dim > config.max_state_dim or action_dim > config.max_action_dim:
        raise ValueError(
            f"action_dim={action_dim} exceeds SmolVLA padding limits "
            f"state={config.max_state_dim}, action={config.max_action_dim}"
        )
    return config


def make_model_stats(metadata: LeRobotDatasetMetadata) -> dict[str, dict[str, Any]]:
    stats = copy.deepcopy(metadata.stats)
    if ACTION not in stats:
        raise ValueError("dataset stats are missing action")
    stats[OBS_STATE] = copy.deepcopy(stats[ACTION])
    return stats


def make_scheduler(
    optimizer: torch.optim.Optimizer,
    *,
    total_steps: int,
    warmup_steps: int,
    peak_lr: float,
    decay_lr: float,
) -> torch.optim.lr_scheduler.LambdaLR:
    if warmup_steps >= total_steps:
        raise ValueError("train.warmup_steps must be smaller than total steps")
    if decay_lr > peak_lr:
        raise ValueError("train.decay_learning_rate cannot exceed train.learning_rate")
    minimum_ratio = decay_lr / peak_lr

    def scale(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return max((step + 1) / warmup_steps, 1.0 / warmup_steps)
        progress = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
        progress = min(max(progress, 0.0), 1.0)
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return minimum_ratio + (1.0 - minimum_ratio) * cosine

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=scale)


def parse_save_steps(value: Any, *, total_steps: int) -> set[int]:
    if not isinstance(value, list) or not all(isinstance(item, int) for item in value):
        raise ValueError("train.save_steps must be a list of integers")
    steps = {int(item) for item in value}
    if any(item <= 0 or item > total_steps for item in steps):
        raise ValueError(f"train.save_steps must be within [1, {total_steps}], got {sorted(steps)}")
    steps.add(total_steps)
    return steps


def require_model_directory(path: Path, key: str) -> None:
    if not path.is_dir() or not (path / "model.safetensors").is_file():
        raise FileNotFoundError(f"{key} is not a complete local model directory: {path}")


def ensure_new_output_dir(path: Path) -> None:
    if path.exists():
        if not path.is_dir() or any(path.iterdir()):
            raise FileExistsError(
                f"run output already exists: {path}. Use a new R## run instead of overwriting it."
            )
    path.mkdir(parents=True, exist_ok=True)


def save_checkpoint(
    *,
    checkpoint_dir: Path,
    step: int,
    policy: Any,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    preprocessor: Any,
    postprocessor: Any,
    update_last_checkpoint: Any,
    save_training_state: Any,
) -> None:
    pretrained_dir = checkpoint_dir / PRETRAINED_MODEL_DIR
    pretrained_dir.mkdir(parents=True, exist_ok=True)
    policy.save_pretrained(pretrained_dir)
    preprocessor.save_pretrained(pretrained_dir)
    postprocessor.save_pretrained(pretrained_dir)
    save_training_state(checkpoint_dir, step, optimizer, scheduler)
    update_last_checkpoint(checkpoint_dir)
    print(f"checkpoint={checkpoint_dir}", flush=True)


def save_run_metadata(
    *,
    output_dir: Path,
    config: dict[str, Any],
    config_path: Path,
    dataset_root: Path,
    metadata: LeRobotDatasetMetadata,
    device: torch.device,
    steps: int,
) -> None:
    resolved = copy.deepcopy(config)
    resolved.setdefault("resolved", {})
    resolved["resolved"].update(
        {
            "config_path": str(config_path),
            "dataset_root": str(dataset_root),
            "steps": steps,
            "device": str(device),
        }
    )
    (output_dir / "resolved_config.yaml").write_text(
        yaml.safe_dump(resolved, sort_keys=False, allow_unicode=True), encoding="utf-8"
    )
    provenance = {
        "git_commit": git_output("rev-parse", "HEAD"),
        "git_dirty": bool(git_output("status", "--porcelain")),
        "dataset_info_sha256": sha256_file(dataset_root / "meta/info.json"),
        "dataset_conversion_sha256": sha256_optional(dataset_root / "meta/conversion.json"),
        "dataset_total_episodes": metadata.total_episodes,
        "dataset_total_frames": metadata.total_frames,
        "dataset_fps": metadata.fps,
        "command": sys.argv,
        "python": platform.python_version(),
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    }
    (output_dir / "provenance.json").write_text(
        json.dumps(provenance, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def init_tracker(config: dict[str, Any], *, args: argparse.Namespace, output_dir: Path) -> Any:
    tracking = require_mapping(config, "tracking")
    enabled = bool(require_value(tracking, "enabled")) if args.wandb is None else bool(args.wandb)
    if not enabled:
        return None
    if str(require_value(tracking, "backend")) != "wandb":
        raise ValueError("Only tracking.backend=wandb is supported")
    import wandb

    wandb_dir = output_dir / "logs/wandb"
    wandb_dir.mkdir(parents=True, exist_ok=True)
    return wandb.init(
        project=str(require_value(tracking, "project")),
        group=str(require_value(tracking, "group")),
        name=str(require_value(tracking, "name")),
        mode=str(require_value(tracking, "mode")),
        tags=list(tracking.get("tags") or []),
        config=config,
        dir=str(wandb_dir),
    )


def print_dataset_summary(
    *,
    metadata: LeRobotDatasetMetadata,
    split: str,
    episode_count: int,
    sample_count: int,
    action_names: list[str],
    chunk_size: int,
    n_action_steps: int,
) -> None:
    print("== Dataset ==")
    print(
        f"root={metadata.root} episodes={metadata.total_episodes} frames={metadata.total_frames} "
        f"tasks={metadata.total_tasks} fps={metadata.fps}"
    )
    print(f"split={split} split_episodes={episode_count} train_samples={sample_count}")
    print(f"action_dim={len(action_names)} action_names={','.join(action_names)}")
    print(
        f"state_proxy=previous_action image_source=constant_black "
        f"chunk_size={chunk_size} n_action_steps={n_action_steps}"
    )


def print_model_summary(policy: Any, config: Any, *, steps: int, batch_size: int) -> None:
    trainable = sum(parameter.numel() for parameter in policy.parameters() if parameter.requires_grad)
    total = sum(parameter.numel() for parameter in policy.parameters())
    print("== Model ==")
    print(f"type=smolvla total_params={total} trainable_params={trainable}")
    print(
        f"freeze_vision_encoder={config.freeze_vision_encoder} "
        f"train_expert_only={config.train_expert_only} train_state_proj={config.train_state_proj}"
    )
    print(f"steps={steps} batch_size={batch_size}")


def numeric_metrics(info: Any) -> dict[str, float]:
    if not isinstance(info, dict):
        return {}
    result: dict[str, float] = {}
    for key, value in info.items():
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            result[str(key)] = float(value)
        elif isinstance(value, torch.Tensor) and value.numel() == 1:
            result[str(key)] = float(value.detach().cpu())
    return result


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_optional(path: Path) -> str | None:
    return sha256_file(path) if path.is_file() else None


def git_output(*args: str) -> str:
    process = subprocess.run(
        ["git", *args],
        cwd=REPO_ROOT,
        check=False,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
    )
    return process.stdout.strip()


def format_duration(seconds: float) -> str:
    if not math.isfinite(seconds):
        return "unknown"
    seconds = max(int(seconds), 0)
    hours, remainder = divmod(seconds, 3600)
    minutes, secs = divmod(remainder, 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


if __name__ == "__main__":
    main()
