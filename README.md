## One project, five coding agents

I asked five coding agents to build an educational PyTorch version of Qwen4-35B-A3B from the same brief. I wanted to review each build in phases, train a smaller model and talk to it. Mostly, I wanted to see whose code I’d enjoy maintaining.

Each implementation went through 3,600 pretraining updates, 800 fine-tuning updates and the same question. The [run records and graphs](eval/bench/) explain where the setups differed. The [comparison](eval/comparison.md) covers the code, the workflow and the replies.

Then I gave each agent [one open research prompt](eval/novel_prompt.md). What would it bet on if it could pick the problem? The [research review](eval/novel_research_eval.md) looks at the ideas and how to test them. Experimental results are still pending.

| Original implementation on `main` | Experiment on `novel_research_eval` |
|---|---|
| [Astra 6.2](https://github.com/ArdeaAI/qwen4-35BA3B-to-torch-astra62) | [Transfer a correction between memories](https://github.com/ArdeaAI/qwen4-35BA3B-to-torch-astra62/tree/novel_research_eval) |
| [Astra 6.3](https://github.com/ArdeaAI/qwen4-35BA3B-to-torch-astra63) | [Teach a decoder when to forget](https://github.com/ArdeaAI/qwen4-35BA3B-to-torch-astra63/tree/novel_research_eval) |
| [Carbon](https://github.com/ArdeaAI/qwen4-35BA3B-to-torch-carbon) | [Reduce interference between writes](https://github.com/ArdeaAI/qwen4-35BA3B-to-torch-carbon/tree/novel_research_eval) |
| [Fable 5.2](https://github.com/ArdeaAI/qwen4-35BA3B-to-torch-fable52) | [Feed prediction errors to later layers](https://github.com/ArdeaAI/qwen4-35BA3B-to-torch-fable52/tree/novel_research_eval) |
| [Neon](https://github.com/ArdeaAI/qwen4-35BA3B-to-torch-neon) | [Update a separate memory from prediction errors](https://github.com/ArdeaAI/qwen4-35BA3B-to-torch-neon/tree/novel_research_eval) |

---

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


## Original README.md and prompts used for each model/harness

```
### qwen4-35BA3B-to-torch
Going to see if I can get qwen into torch

I want to try to get Qwen4-35B-A3B translated into a pytorch model. The weights don't matter. I am talking about the actual python code for pytorch for it to have the same model topology, activations, etc. This is an educational repo for me to learn this as I walk through it.

The goal is to be able to see how training works by feeding it material to train on, and then having it do predections from a base-level after pre-training. We will then get into what post-training looks like.

We want to have lots of developer niceties such as it saving model snapshots per run in the ignored `./model/` dir and the helpful results to see with matplotlib graphs in the `./results/` dir. Each of these should be automatically named `YYYYMMDD_HHMMSS-slug-for-run`. The data we use should remain organized in `./datasets/`.

We want to use `uv` and `poethepoet` for running scripts so that I can either run something like `uv run train` with a default dataset, `uv run prompt "my text"`, or `uv run app` which will start a nice TUI using `https://ratatui.rs/` that uses arrow keys, enter, space, and backspace for navigation and selection. The TUI can have 'q' for quit, but it should not override any default terminal behaviors like `ctrl-c` or taking over mouse control/scrolling.
```

### Original Prompt

```
Take a look at the ./README.md and come up with a starting plan. You should do this in logical phases where I review the code and make a commit or tell you to correct at the end of each phase before telling you to continue. You should start simply with the repo structure and where you plan to put everthing.
```

### Follow-up after phases

```
Overwrite the README.md with a proper one that follows typical OSS GitHub repo standards with a good, but concise usage guide inline. I did this same repo across several models/agents to compare the choices and code style of each. This one was Astra 6.2 in the codex cli.
```
then
```
Make the total number of optimizer updates configurable for every training stage this repository already implements. I need to enter an arbitrary positive integer in the TUI and specify it through the CLI for pretraining, supervised post-training, and DPO wherever those stages exist.

One step means one completed optimizer update. If I request 37 steps, a successful run must perform exactly 37 updates, including when a dataset traversal ends before step 37 or the limit falls partway through an epoch. Preserve the existing defaults and CLI flags when I omit the override. Follow this repo's naming and UI conventions. Show the selected total before starting, validate the value, and make progress and the final checkpoint reflect the completed count.

Inspect each stage first. If both interfaces already satisfy this, verify them and leave the implementation alone. Limit edits to the step controls and their focused tests. Preserve model presets, architecture, objectives, tokenization, and data loading.

Verify an off-menu count, invalid input, and default behavior. Report the exact command, TUI keys, test results, and any failure for every supported stage. Leave changes uncommitted and unstaged.
```


## License

[MIT License with Attribution](LICENSE) - Copyright (c) 2026 Ardea AI Corp.
