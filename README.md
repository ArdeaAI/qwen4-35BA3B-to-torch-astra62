# qwen4-35BA3B-to-torch
Going to see if I can get qwen into torch

I want to try to get Qwen4-35B-A3B translated into a pytorch model. The weights don't matter. I am talking about the actual python code for pytorch for it to have the same model topology, activations, etc. This is an educational repo for me to learn this as I walk through it.

The goal is to be able to see how training works by feeding it material to train on, and then having it do predections from a base-level after pre-training. We will then get into what post-training looks like.

We want to have lots of developer niceties such as it saving model snapshots per run in the ignored `./model/` dir and the helpful results to see with matplotlib graphs in the `./results/` dir. Each of these should be automatically named `YYYYMMDD_HHMMSS-slug-for-run`. The data we use should remain organized in `./datasets/`.

We want to use `uv` and `poethepoet` for running scripts so that I can either run something like `uv run train` with a default dataset, `uv run prompt "my text"`, or `uv run app` which will start a nice TUI using `https://ratatui.rs/` that uses arrow keys, enter, space, and backspace for navigation and selection. The TUI can have 'q' for quit, but it should not override any default terminal behaviors like `ctrl-c` or taking over mouse control/scrolling.

## Repository layout

`qwentorch/main.py` is the entry point for `uv run app`. Both presets now connect the vision encoder, language decoder, and prediction heads. Start with the [Qwen4 architecture map](docs/architecture.md), [run the language decoder](docs/architecture.md#run-the-language-decoder), or [follow an image through the full model](docs/architecture.md#run-an-image-and-text-prompt).

```text
qwentorch/
  main.py         Command entry points for app, train, and prompt
  model/          PyTorch configuration, language decoder, vision encoder, and their integration
    config.py     Official and tiny dimensions for the same architecture
    decoder.py    Language decoder, next-token head, and auxiliary multi-token predictor
    vision.py     Patch embedding, spatial attention, and patch merging
    multimodal.py Combine visual features and text, then score the prompt
  data.py         Text and image preparation, tokenization, and batching
  train.py        Pretraining loop
  generate.py     Load a checkpoint and predict the next tokens
  runs.py         Name runs, save snapshots and metrics, and plot results
  posttrain.py    Instruction tuning from a saved base model
tui/              Ratatui interface to the Python commands
tests/            Tests for each implemented capability
datasets/         Training material, including the default example
model/<run>/      Model snapshots
results/<run>/    Metrics and matplotlib plots
```

A run uses the same `YYYYMMDD_HHMMSS-slug-for-run` name under both `model/` and `results/` so each plot can be traced back to its snapshots.
