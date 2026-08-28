# MG-E009 SmolVLA retarget baseline

This is the first Motion Generation experiment in the new `walle/` workspace.

## Baseline contract

- Dataset: 31,008 retargeted episodes, 2,122,412 frames, 10 Hz, 13 action channels.
- Training split: 26,564 episodes.
- Text: the source sequence caption stored as the LeRobot task.
- State: the previous action frame, used as a realized-state proxy.
- Visual input: a constant black image; this experiment does not test visual control.
- Target: 30 current/future actions (3 seconds at 10 Hz).
- Inference execution window: the first 10 predicted actions (1 second).
- Objective: the original SmolVLA flow-matching behavior-cloning loss, without an additional
  smoothness loss.

The source Parquet files are not rewritten. The training dataset wrapper derives the state proxy
and black image in memory.

## Known limitations

- There is no observation history or previous executed chunk beyond one previous action frame.
- There is no explicit terminal-state signal.
- Every frame of an episode sees the complete sequence caption.
- Repeated counts and multi-stage progress therefore remain intentionally unsolved in this
  baseline.
- Motion-X++ captions are often paragraph-length, while AMASS captions are generally shorter and
  have mixed annotation sources.

## Commands

Run from `/data/workspace/kirby/lerobot`.

Validate the Parquet schema and one wrapped sample without loading SmolVLA:

```bash
uv run --extra training python walle/scripts/train/train_smolvla_baseline.py \
  --config walle/experiments/motion_generation/MG-E009_smolvla_walle-retarget-v001_baseline/experiment.yaml \
  --validate-only
```

Run one forward pass without writing an experiment directory:

```bash
uv run --extra training --extra smolvla python walle/scripts/train/train_smolvla_baseline.py \
  --config walle/experiments/motion_generation/MG-E009_smolvla_walle-retarget-v001_baseline/experiment.yaml \
  --dry-run --no-wandb
```

Start the full baseline:

```bash
uv run --extra training --extra smolvla python walle/scripts/train/train_smolvla_baseline.py \
  --config walle/experiments/motion_generation/MG-E009_smolvla_walle-retarget-v001_baseline/experiment.yaml
```

Use a new run ID and output directory for retries or new seeds; do not overwrite `R01`.
