# MiniWalle scripts

Place new reusable commands in one of these lifecycle directories:

- `dataset/`: dataset validation, compilation, and conversion
- `train/`: model training entry points
- `eval/`: fixed-prompt and checkpoint evaluation
- `infer/`: policy serving and action generation
- `debug/`: sample inspection and diagnostics

Scripts should be driven by experiment or dataset configuration and must not be named after a
single experiment number.
