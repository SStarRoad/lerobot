# MiniWalle experiment and script conventions

These rules apply to all work under `walle/`.

## Directory boundary

- Put experiment definitions, registries, hypotheses, and evaluation prompt sets in
  `walle/experiments/`.
- Put reusable MiniWalle data, training, evaluation, inference, and debugging entry points in
  `walle/scripts/`.
- Do not add new work to `vla_wa/`; it is retained only for historical compatibility.
- Keep upstream-grade reusable LeRobot implementation in `src/lerobot/`. Do not copy upstream
  library code into `walle/`.
- Keep human-motion retargeting in the `miniwalle-robotics` repository, not in this repository.

## Experiment identity

Use a stable track ID plus a three-digit sequence:

- `MG-E###`: Motion Generation, including expressive text-to-motion work.
- `HV-E###`: Harness VLA, including tool use, navigation, and composed capabilities.

Use this experiment name format:

```text
<track>-E<NNN>_<model>_<dataset-release>_<single-main-variable>
```

Examples:

```text
MG-E009_smolvla_walle-retarget-v001_baseline
MG-E010_smolvla_walle-retarget-v001_caption-clean
MG-E011_smolvla_walle-retarget-v002_segmented
HV-E001_smolvla_tool-use-baseline
```

An experiment represents one hypothesis. Do not encode every hyperparameter in its name.
Record batch size, learning rate, epochs, chunk size, data mixture, and freeze settings in the
experiment config. Include a setting in the name only when it is the main variable being tested.

Record ancestry explicitly as `parent: MG-E###`; do not create names such as
`experiment7_exp6_plus_*`.

## Run identity

Use a separate run ID for repeated executions of one experiment:

```text
MG-E009-R01-s1000
MG-E009-R02-s2000
```

- `R##` is the execution number within the experiment.
- `s####` is the random seed.
- Timestamps belong in metadata, not in the stable experiment ID.
- W&B group uses the experiment ID, for example `MG-E009`.
- W&B run name uses the full run ID, for example `MG-E009-R01-s1000`.

Each run must preserve its resolved config, Git commit, dataset release and manifest hash,
launch command, environment summary, checkpoints, logs, and evaluation artifacts.

## Dataset identity

- Version datasets independently from experiments, for example `walle-retarget-v001`.
- A LeRobot compilation of that release may use `walle-retarget-v001-lerobot-v001`.
- Do not use experiment IDs as dataset versions.
- `full-v1`, `final`, `new`, and repeated suffixes are transitional names, not release names.
- The current retarget dataset has 15 canonical human joints as its source abstraction but 13
  Protocol V3 action channels as its training target. Do not label a 13-channel training
  experiment as `15d` merely because its source retargeter uses 15 human joints.

## Script naming

- Scripts must be reusable and named by capability, not by experiment number.
- Prefer configuration-driven scripts over files such as `train_experiment9.sh` or
  `build_miniwalle_exp9_dataset.py`.
- Organize new scripts by lifecycle under `walle/scripts/`: `dataset/`, `train/`, `eval/`,
  `infer/`, and `debug/`.
- Keep one-off historical launchers in the legacy area; do not use them as templates for new
  experiments.

Historical Experiments 1-8 keep their existing names and paths. New Motion Generation work
starts at `MG-E009`; Harness VLA starts at `HV-E001`.
