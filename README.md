# qwen4-35BA3B-to-torch
Going to see if I can get qwen into torch

I want to try to get Qwen4-35B-A3B translated into a pytorch model. The weights don't matter. I am talking about the actual python code for pytorch for it to have the same model topology, activations, etc. This is an educational repo for me to learn this as I walk through it.

The goal is to be able to see how training works by feeding it material to train on, and then having it do predections from a base-level after pre-training. We will then get into what post-training looks like.

We want to have lots of developer niceties such as it saving model snapshots per run in the ignored `./model/` dir and the helpful results to see with matplotlib graphs in the `./results/` dir. Each of these should be automatically named `YYYYMMDD_HHMMSS-slug-for-run`. The data we use should remain organized in `./datasets/`.

We want to use `uv` and `poethepoet` for running scripts so that I can either run something like `uv run train` with a default dataset, `uv run prompt "my text"`, or `uv run app` which will start a nice TUI using `https://ratatui.rs/` that uses arrow keys, enter, space, and backspace for navigation and selection. The TUI can have 'q' for quit, but it should not override any default terminal behaviors like `ctrl-c` or taking over mouse control/scrolling.

## Pretrain on text

Run `uv run train` (or `uv run poe train`) to train a randomly initialized tiny model on the CPU. The default corpus repeats a short color sequence so you can watch the model learn it in 80 AdamW updates. To use your own material, put a UTF-8 text file in `datasets/` and pass its path. [Default training text](datasets/lantern.txt)

```sh
uv run train
uv run train --dataset datasets/my-text.txt --steps 200 --slug my-first-run
uv run train --help
```

**Follow one update.** The tiny tokenizer uses one ID per byte and adds ID 500 at each end of the file. Suppose a sampled window starts at the beginning of a file containing `ABC`. Inputs `[500, 65, 66]` have next-token targets `[65, 66, 67]`. The auxiliary multi-token predictor also sees the actual next token and aims one token further ahead, so its targets are `[66, 67]`. Each update samples contiguous windows, computes `next_token_loss + 0.1 * mtp_loss`, clips the gradient norm to 1, and applies AdamW. Text alone supplies no gradient to the vision encoder. The sparse attention indexer chooses blocks by integer index and receives no gradient from either loss. [Window sampling](qwentorch/data.py) · [Training loop](qwentorch/train.py)

**Try the official dimensions.** `--preset official` uses the same training loop with the published Qwen4-35B-A3B architecture and ordinary-text tokenizer. The first use fetches the pinned 4.8 MB BPE vocabulary. For offline use, pass `--vocab-file /path/to/tiktoken.model`. The full model has 56.8 billion parameters, about 114 GB for its bfloat16 weights alone. Gradients, optimizer state, and activations require additional memory on the selected device. [Preset dimensions](docs/architecture.md#what-shrinks-for-a-local-run) · [Qwen vocabulary](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/c93e56b88723044caa5fb44d752795e41f7a0cc8/tiktoken.model)

**Inspect a run.** The command prints next-token loss on the same first training window before and after training. This measures how well the model fits material it saw. Each run writes three files under the current working directory.

| File | Contents |
|---|---|
| `model/<run>/checkpoint.pt` | Final model weights, config, tokenizer identity, training settings, and the two fixed-window losses |
| `results/<run>/metrics.csv` | Next-token, multi-token, and combined loss for each optimizer update |
| `results/<run>/loss.png` | The two prediction losses plotted over optimizer steps |

## Prompt a saved checkpoint

```sh
uv run prompt "After red comes" --max-new-tokens 7 --trace
```

With the default lantern training run, this printed `After red comes green.` The first prediction was ID 32, a space. The model then saw `After red comes ` and predicted ID 103, the byte for `g`. Each step scores the growing prefix, takes the highest-scoring ordinary text or end-of-text token at the final position, and feeds that prediction back into the model. The trace prints each chosen ID and its bytes to stderr. Stdout contains the prompt and its continuation. [Greedy decoding loop](qwentorch/generate.py)

The command loads the most recently saved `model/*/checkpoint.pt` in the current directory. Pass `--checkpoint model/<run>/checkpoint.pt` to reproduce a particular run. The snapshot selects the tiny byte tokenizer or the official Qwen tokenizer. An official checkpoint accepts the same offline `--vocab-file` as training. Generation stops at end of text, the requested token count (32 by default), or the model's context limit. The beginning token counts toward that limit. An overlong prompt produces an error. Use `uv run poe prompt` with the same arguments for the Poe task.

## Instruction-tune a saved checkpoint

Use the checkpoint path printed by `train` in place of `<base-run>`. Both presets use the tokenizer and model dimensions recorded in that checkpoint.

```sh
uv run posttrain --checkpoint model/<base-run>/checkpoint.pt
uv run prompt "Reply with the color following red:" --checkpoint model/<tuned-run>/checkpoint.pt
```

The bundled JSONL file contains 12 training instructions and three held-out prompts about the lantern's color cycle. To supply your own examples, pass `--dataset datasets/my-instructions.jsonl`. Each line contains `split` (`train` or `eval`), `prompt`, and `response`. Prompt and response are literal text. For example, the response to `Name the color after red:` is `" green"`, including its leading space. Keep the two splits' prompts disjoint. [Bundled instruction pairs](datasets/lantern-instructions.jsonl)

**Follow one update.** The model sees the prompt and preceding answer tokens. Only predictions of the answer and its end-of-text token contribute to cross-entropy. The final prompt position predicts the first answer token. The default run makes one AdamW update per training pair and shuffles the pairs each epoch. Twelve epochs give 144 updates. [Data preparation](qwentorch/data.py) · [Supervised loss and optimizer](qwentorch/posttrain.py)

Before and after tuning, the command greedily completes each held-out prompt with the same token budget. An exact match requires the expected response bytes followed by end-of-text. In the tiny lantern run, the base checkpoint matched **0 of 3** and the tuned checkpoint matched **3 of 3**. These examples test new wording for the same three color transitions.

The command saves a separate `model/<tuned-run>/checkpoint.pt` with the parent checkpoint path. Under `results/<tuned-run>/`, `comparison.json` records every prompt, expected answer, and both completions. `metrics.csv` and `loss.png` show the training response loss. Use `uv run poe posttrain` with the same arguments for the Poe task.

## Use the terminal interface

Run `uv run app` or `uv run poe app` in the directory where you want to read and write runs. The inline menu uses Ratatui through its Python bindings. [PyTatui](https://pypi.org/project/pytatui/)

- **Train on text** offers the bundled lantern corpus and `.txt` files under `datasets/`. Choose the file, then the preset to start training. Tiny is selected first. Both presets use the training command's CPU defaults.
- **Prompt a checkpoint** lists completed checkpoints under `model/`, newest first. Choose a run, type the text to continue, and press Enter. Spaces and `q` are ordinary characters in the text editor.
- **Instruction tuning** asks for a starting checkpoint and a JSONL dataset. The resulting checkpoint appears in the prompt menu when tuning finishes.

In menus, ↑ and ↓ move the highlight, Enter or Space selects, Backspace or Esc goes back, and `q` quits. Ctrl-C interrupts the app, including an active training or prompting command. Command output stays in the terminal's scrollback, and the menu returns after the command finishes. The mouse wheel stays available for normal scrolling. [Menu and keyboard handling](tui/qwen_menu.py) · [Command dispatch](qwentorch/main.py)

## Repository layout

`qwentorch/main.py` is the entry point for `uv run app`. Both presets now connect the vision encoder, language decoder, and prediction heads. Start with the [Qwen4 architecture map](docs/architecture.md), [run the language decoder](docs/architecture.md#run-the-language-decoder), or [follow an image through the full model](docs/architecture.md#run-an-image-and-text-prompt).

```text
qwentorch/
  main.py         Entry point for app
  model/          PyTorch configuration, language decoder, vision encoder, and their integration
    config.py     Official and tiny dimensions for the same architecture
    decoder.py    Language decoder, next-token head, and auxiliary multi-token predictor
    vision.py     Patch embedding, spatial attention, and patch merging
    multimodal.py Combine visual features and text, then score the prompt
  data.py         UTF-8 and official tokenization, training windows, and targets
  train.py        Entry point for train, optimizer loop, and per-step metrics
  generate.py     Entry point for prompt, checkpoint loading, and greedy decoding
  runs.py         Paired run directories, checkpoint writes, and loss plots
  posttrain.py    Supervised instruction tuning and held-out checkpoint comparison
tui/              Inline Ratatui menus and keyboard navigation
tests/            Tests for each implemented capability
datasets/         Training material, including the default example
model/<run>/      Model snapshots
results/<run>/    Metrics and matplotlib plots
```

A run uses the same `YYYYMMDD_HHMMSS-slug-for-run` name under both `model/` and `results/` so each plot can be traced back to its snapshots.
