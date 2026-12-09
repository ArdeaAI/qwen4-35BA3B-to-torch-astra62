# Qwen4-35B-A3B in PyTorch

An educational PyTorch implementation of the Qwen4-35B-A3B architecture. Both the tiny and official presets use the same mixture-of-experts language decoder, vision encoder, and multi-token prediction head. The text training commands let you start from random weights, inspect next-token predictions, and see how instruction tuning changes the answers. [Architecture walkthrough](docs/architecture.md)

**Astra 6.2** built this version in `codex-cli`. It is part of a comparison of how different models and coding agents structure and write the same project.

## Quickstart

The project requires Python 3.14 or newer and uses uv for setup. The default demo runs on a CPU. [Install uv](https://docs.astral.sh/uv/getting-started/installation/)

```sh
git clone https://github.com/ArdeaAI/qwen4-35BA3B-to-torch-codex.git
cd qwen4-35BA3B-to-torch-codex
uv sync --locked --python 3.14

uv run train
uv run prompt "After red comes" --max-new-tokens 7
```

The tiny preset trains for 80 updates on a repeating color sequence. An example completion is `After red comes green.` Prompting loads the newest checkpoint. Add `--trace` to see each predicted token or `--checkpoint PATH` to select a specific run. [Bundled training text](datasets/lantern.txt)

To train on your own UTF-8 text, pass `--dataset datasets/my-text.txt` to `train`. The `--preset official` option uses the published dimensions and Qwen tokenizer. Its bfloat16 weights alone require about 114 GB, with additional memory needed for training. [Preset definitions](qwentorch/model/config.py)

## Instruction tuning

Use the checkpoint path printed by `train` in place of `model/BASE_RUN/checkpoint.pt`. Tuning writes a separate checkpoint, which the next `prompt` command will pick up.

```sh
uv run posttrain --checkpoint model/BASE_RUN/checkpoint.pt
uv run prompt "Reply with the color following red:"
```

The bundled dataset has 12 training pairs and three held-out prompts. Only the response and end-of-text tokens contribute to the supervised loss. To use your own JSONL, pass `--dataset PATH` to `posttrain`. Each line needs a `prompt`, a `response`, and a `split` of `train` or `eval`. [Example dataset](datasets/lantern-instructions.jsonl) · [Supervised loss](qwentorch/posttrain.py)

Both training commands save weights to `model/<run>/checkpoint.pt` and write `metrics.csv` and `loss.png` under `results/<run>/`. Instruction tuning also writes `comparison.json` with the base and tuned completions for each held-out prompt.

## Terminal interface

Run `uv run app` to train, select a checkpoint to prompt, or instruction-tune from an inline Ratatui menu. Use ↑/↓ to move, Enter or Space to select, Backspace or Esc to go back, and `q` to quit. Ctrl-C interrupts an active command. Output stays in terminal scrollback.

## Development

Run `uv run poe devops` for lint, type checks, and tests. The architecture guide includes an optional comparison against the pinned Transformers implementation. [Reference test instructions](docs/architecture.md#run-the-language-decoder)

## License

The Ardea AI Corp Internal Use License applies. Use outside designated Ardea AI projects requires written permission. [License terms](LICENSE)
