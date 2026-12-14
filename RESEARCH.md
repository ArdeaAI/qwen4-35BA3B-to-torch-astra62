# Can a cached context accept someone else's correction?

Two records agree that Mira lives in Rome but disagree about everyone else's address. A donor corrects Mira's city to Lima. Can we transfer that change to the recipient's recurrent memory and still recover its other addresses?

My bet is that a decoder can learn to make these corrections reusable. One donor difference could update many cached contexts at a cost independent of recipient prefix length. Producing the difference still takes two donor encodings unless they already exist. This pilot tests editability. At its eight-token scale, the three FP32 matrices take 12 KiB per recipient, versus 64 bytes for the token IDs.

## Mechanism and novelty

Let `S(X)` be the terminal DeltaNet matrices after the tiny Qwen4 decoder reads record `X`. Train the ordinary next-token head to answer from this state, with gradients through all three encodings.

```text
patch  = S(donor after) - S(donor before)
edited = S(recipient before) + patch
```

Only the matrices cross into the query segment. Sparse-attention keys, convolution buffers, lexical history and residual streams start fresh. Each record is encoded in sequence. Contextual keys, decay and later writes can change how the encoder represents the same fact. Patch addition commutes by construction. The empirical question is whether the resulting state answers like the revised recipient.

| Precedent | What it already covers |
|---|---|
| Tensor-product variable binding | An explicitly additive role/filler representation admits exact replacement. It supplies a constructive oracle for this task. [Smolensky](https://www.sciencedirect.com/science/article/pii/000437029090007M) |
| State and document souping | Recurrent states can be interpolated, and an SSM can learn to answer questions from pooled, independently encoded documents. [Pióro et al.](https://arxiv.org/abs/2406.08423), [Jafari et al.](https://arxiv.org/abs/2505.24033) |
| Transferable edits and latent analogies | Yin et al. learn an edit encoder on text and code. Dats trains an encoder/decoder to transfer example-pair differences on ARC. Both edit reuse and the arithmetic have clear precedents. [Yin et al.](https://arxiv.org/abs/1810.13337), [Dats](https://proceedings.mlr.press/v326/dats26a.html) |
| Interventions on learned representations | Interchange intervention training supervises counterfactual outputs. Binding-ID interventions can change in-context assignments. [Geiger et al.](https://proceedings.mlr.press/v162/geiger22a.html), [Feng and Steinhardt](https://proceedings.iclr.cc/paper_files/paper/2024/file/9d1b7fc578c0d2d6431fc26d736ecaf3-Paper-Conference.pdf) |

The contribution I would defend is **training native recurrent language-model memory to accept address-specific revisions that compose across donors after supervision on single edits**. The test requires recipient-specific facts to survive and makes endpoint copying insufficient. I found no demonstration of that combination in the work above. Priority remains uncertain.

## Experiment

Each record contains four randomly ordered key/value pairs. A and B initially share a value in the recipient. Both donors have conflicting bystander values. Training reads four worlds per episode, the donor and recipient before and after one revision. Half the loss is their mean query cross-entropy. The other half supervises one extra answer about the revised recipient. All five terms use the same unmarked key, chosen to be the edited key half the time. Argmax covers the full 512-token vocabulary.

| Arm | Source for the extra answer | Purpose |
|---|---|---|
| Stock | Fourth full-prompt logit, reused | Intact decoder with stock initialization |
| Replay | Re-encoded revised recipient memory | Matched bottleneck, data, graph, read count and labels |
| Transport | Original recipient memory plus the donor difference | Routes the extra answer loss through the edit |

Replay and transport start with identical weights per seed. In both, the four heads per DeltaNet start with zero-input scalar decay half-lives of 1, 3, 8 and 24 tokens to span the prefix length. Decay remains trainable. Replay isolates the training effect. All arms have the same parameter count.

**Held-out challenge.** Apply edits from two independently ordered donors to A and B. Query all four keys independently. Exchange the addresses receiving the new values and query again. Across assignments, each donor keeps its token multiset and serialization order. In 128 episodes the *before* records are identical. In the other 128 the *after* records are identical. A deterministic reader using just the shared endpoint must give the same answers to different targets. The runner also applies the same patch objects to a second recipient with different bystander values and independently sampled order.

Entire unordered key sets are disjoint across splits. Transitions of circular distance 1 or 2 on a ring of 16 values are reserved for evaluation in both directions. Individual symbols are shared. The first two-edit composition is at evaluation. The runner computes revised-recipient states separately for readback diagnostics.

## Prediction and decision

The primary metric is **both-assignment exact accuracy**. Each success requires eight correct answers, including both bystanders under both assignments. The effect is transport minus replay training, evaluated with the same patch operation on the same 256 episodes. The bootstrap resamples whole episodes after pairing across arms and seeds. Its interval is conditional on the three trained seed pairs.

I predict the gain from single-edit training survives composition and exceeds any improvement in ordinary readback. I would fund a larger study if all three conditions hold.

- Both memory arms average at least 70% both-assignment exact when given the true re-encoded recipient.
- Transport achieves at least 60% in each endpoint condition, averaged over seeds, and 40% when both assignments must work on **both** recipients.
- The primary gain averages at least 10 percentage points and is positive for every seed. Subtracting the gain on re-encoded recipients leaves at least 5 points.

Good readback and good single edits followed by failed composition reject the prediction at this scale. Success in only one endpoint condition leaves an endpoint-only shortcut open. Strong zero-shot editing by the replay arm would weaken the case for special training. Failed re-encoded readback makes the composition result inconclusive.

The report also divides the Frobenius distance from edited to re-encoded state by the distance from original to re-encoded state. A ratio below one means the patch moved the matrices closer. Accurate answers with large error support functional interchangeability while weakening a claim about matrix equality. The task tests four synthetic bindings. General language, conflicting edits, erasure and serving efficiency remain open.

## Run and review

From the repo root on the M4 Max, run

```sh
uv run --locked python -m qwentorch.research.run_edits
```

The runner generates synthetic inputs and uses the tiny text preset, FP32 and four CPU threads. Each of three seeds supplies the same schedule to all arms. Each arm gets 512 AdamW updates of 16 episodes. The two memory arms process 303,104 training token positions per seed. Stock processes 294,912 with a different attention pattern. Token counts describe exposure. The runner also records wall times, total parameters and the count receiving gradients at the final update.

Open the printed path to `results/memory-edits-*/SUMMARY.md`. The directory includes settings, source hashes, input schedules, per-episode measurements, training traces and final weights. Each invocation gets a fresh directory. Only a completed comparison writes the summary.

1. Trace the optional matrix carry from the scan through the decoder. [Recurrence](qwentorch/model/delta_net.py#L18), [decoder](qwentorch/model/decoder.py#L98)
2. Inspect the edit operator and the worlds it has to distinguish. The tests include a symbolic oracle for both assignments. [Edit operator](qwentorch/research/memory_edit.py#L24), [generator](qwentorch/research/bindings.py#L49), [tests](tests/test_memory_edits.py)
3. Compare the fifth training query in the matched arms, then follow the edits through the evaluator. [Training loss](qwentorch/research/edit_trial.py#L32), [held-out evaluation](qwentorch/research/edit_trial.py#L62), [runner and decision rule](qwentorch/research/run_edits.py#L110)

Run the tests separately.

```sh
uv run --locked python -m pytest -q tests/test_memory_edits.py tests/test_decoder.py
```

**Handoff.** Start with the fifth query and the paired donor records. The code has had static review, lint and type checking. The tests and experiment are unrun. Runtime, learning curves and the prediction remain unverified.
