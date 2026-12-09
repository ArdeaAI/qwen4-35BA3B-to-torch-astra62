# How a prompt moves through Qwen4

The published Qwen4-35B-A3B has a language decoder, a vision encoder, and an auxiliary multi-token predictor. We will build them with randomly initialized weights. Phase 2 defines their dimensions in two immutable Python presets. Reading either preset allocates no tensors. [Local configuration](../qwentorch/model/config.py) · [Pinned Qwen configuration](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/c93e56b88723044caa5fb44d752795e41f7a0cc8/config.json)

```mermaid
flowchart TD
    ids["Token IDs"] --> embeddings["Token embeddings"]
    pixels["Image patches and grid"] --> encoder["Vision encoder"]
    encoder --> merger["Merge each 2 by 2 patch group"]
    embeddings --> sequence["Sequence of decoder inputs"]
    merger -->|"Fill image positions"| sequence
    sequence --> streams["Four residual streams"]
    ids -->|"Bigrams and trigrams at layer 2"| decoder["Decoder blocks"]
    streams --> decoder
    decoder --> mixer["Final stream mixer"]
    mixer --> logits["Language head produces next-token scores"]
    decoder -->|"Residual streams"| mtp["Auxiliary multi-token predictor"]
    next["Next token embedding"] --> mtp
```

## Follow one input

1. **Text.** Each token ID selects one vector from the embedding table. A text-only prompt goes straight to the decoder. With an image, the processor also supplies placeholder IDs, image patches, and their grid coordinates. The original IDs stay available for the decoder's n-gram lookups. [Multimodal forward pass](https://github.com/huggingface/transformers/blob/99072df78023800debf516bf7f37b92ba39ebfeb/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py#L2322-L2403)
2. **Vision.** A 3D convolution embeds each RGB patch spanning two frames and 16 × 16 pixels. The encoder adds interpolated position embeddings and applies self-attention and a GELU feed-forward network. The merger groups four neighboring patches and projects them to decoder width. For an input grid of one temporal group by 4 × 4 patches, the tiny encoder produces 16 vectors of width 32. The merger emits four vectors of width 64, one for each image placeholder. The decoder uses time, row, and column coordinates for rotary positions. [Vision encoder and merger](https://github.com/huggingface/transformers/blob/99072df78023800debf516bf7f37b92ba39ebfeb/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py#L1777-L2024)
3. **Decoder.** Each input vector starts four residual streams. A learned gate mixes them before each attention or expert operation and feeds the result back into the streams. Three Gated DeltaNet layers use a causal convolution and a recurrent state. Every fourth layer uses Qwen Sparse Attention (QSA). Its indexer scores groups of past tokens to select which keys the query attends to. This is the checkpoint's `full_attention` entry. Before attention in layer 2 (Python index 1), the original token IDs supply hashed bigram and trigram embeddings. [Decoder blocks](https://github.com/huggingface/transformers/blob/99072df78023800debf516bf7f37b92ba39ebfeb/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py#L1494-L1576) · [QSA indexer](https://github.com/huggingface/transformers/blob/99072df78023800debf516bf7f37b92ba39ebfeb/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py#L1295-L1363)
4. **Experts and next-token prediction.** After attention, each block routes each token through a subset of SiLU-gated feed-forward experts. Their weighted outputs are added to a separately gated shared expert. After the last block, a final mixer reduces the four streams to one vector per position. A separate output matrix projects it to vocabulary scores. With the tiny preset, a batch of two 12-token sequences produces logits shaped `[2, 12, 512]`. [Expert routing](https://github.com/huggingface/transformers/blob/99072df78023800debf516bf7f37b92ba39ebfeb/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py#L651-L754) · [Language head](https://github.com/huggingface/transformers/blob/99072df78023800debf516bf7f37b92ba39ebfeb/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py#L2659-L2688)
5. **Multi-token prediction (MTP).** The auxiliary branch combines the next token's embedding with the preceding decoder streams. It normalizes and projects each input, sums the projections, and applies its own sparse-attention decoder block to predict a further token. The checkpoint contains the MTP parameters. The pinned Transformers implementation skips those weights, so the forward-path reference for this branch is SGLang. [Checkpoint index](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/c93e56b88723044caa5fb44d752795e41f7a0cc8/model.safetensors.index.json) · [MTP input fusion](https://github.com/sgl-project/sglang/blob/436aaf05c23fb61b8ad17316c3a376a6334896c8/python/sglang/srt/models/qwen4_exp_mtp.py#L102-L120) · [MTP forward pass](https://github.com/sgl-project/sglang/blob/436aaf05c23fb61b8ad17316c3a376a6334896c8/python/sglang/srt/models/qwen4_exp_mtp.py#L196-L229)

## What shrinks for a local run

The tiny preset keeps one complete four-layer decoder cycle, n-gram injection, all four residual streams, the shared expert, the vision merger, and the MTP branch. These settings change the amount of work each component does. [Preset definitions](../qwentorch/model/config.py)

| Dimension | Official | Tiny |
|---|---:|---:|
| Decoder layers × hidden width | 40 × 2,048 | 4 × 64 |
| Vocabulary / context length | 248,320 / 1,048,576 | 512 / 128 |
| DeltaNet key / value heads, width per head | 16 / 32, width 128 | 2 / 4, width 16 |
| QSA query / key-value heads, width per head | 16 / 2, width 256 | 4 / 1, width 32 |
| QSA index head width / token budget | 128 / 2,048 | 16 / 16 |
| Rotary frequency pairs for time / row / column | 11 / 11 / 10 | 2 / 1 / 1 |
| Routed experts selected / available | 8 / 256 | 2 / 8 |
| Feed-forward width in each routed or shared expert | 512 | 32 |
| Residual mixer rank | 256 | 8 |
| N-gram base vocabulary / embedding width | 10,000,000 / 2,048 | 257 / 64 |
| Vision blocks / heads | 27 / 16 | 2 / 4 |
| Vision hidden / feed-forward / output width | 1,152 / 4,304 / 2,048 | 32 / 64 / 64 |
| Learned vision position grid | 48 × 48 | 8 × 8 |
| Text parameter dtype | bfloat16 | float32 |

The tiny vocabulary reserves ID 500 for both beginning and end of text, 501 and 502 for the vision delimiters, 503 for image placeholders, and 504 for video placeholders. Its input IDs belong to this local vocabulary. The published tokenizer emits IDs for the official preset.

To inspect a preset from the checkout, run `uv run python -c 'from qwentorch.model.config import TINY_CONFIG; print(TINY_CONFIG.vision_config)'`. The configuration tests check the complete official preset against the pinned JSON digest and verify the dimensions shared across components. [Configuration tests](../tests/test_config.py)

## Run the language decoder

From the checkout, run this example with `uv run python`. It initializes 578,696 language and MTP parameters. Each of the four input IDs gets a row of 512 next-token scores. If MTP is enabled, its first row uses the decoder state at ID 7 and the embedding of ID 12 to score the following token, whose observed ID is 25.

```python
import torch

from qwentorch.model.config import TINY_CONFIG
from qwentorch.model.decoder import Qwen4LanguageModel

model = Qwen4LanguageModel(TINY_CONFIG.text_config).eval()
with torch.no_grad():
    output = model(torch.tensor([[7, 12, 25, 9]]), predict_multiple_tokens=True)
print(output.logits.shape)      # [1, 4, 512]
print(output.mtp_logits.shape)  # [1, 3, 512]
```

Start in `Qwen4LanguageModel.forward` and follow one block. The tensor called `streams` has shape `[batch, tokens, 4, hidden_width]`. Each mixer combines its four streams before the attention or expert calculation and distributes the update back across them. The second block also reads the original token IDs for its n-gram features. [Decoder and prediction heads](../qwentorch/model/decoder.py) · [Residual connections and experts](../qwentorch/model/layers.py) · [N-gram embedding](../qwentorch/model/ngram.py)

The decoder processes full, equal-length, unpadded sequences. DeltaNet updates its memory one token at a time. QSA builds an explicit attention mask so you can inspect which complete blocks and current tail each query sees. Like the pinned reference, it uses PyTorch's `topk` for selection. When past blocks tie at the cutoff, their selection order can vary with tensor shape or backend. Only the selected indices reach the attention mask, so learning the indexer's weights requires a training signal beyond next-token loss. The dense mask uses quadratic memory in sequence length. Use the tiny preset for this walkthrough. [DeltaNet recurrence](../qwentorch/model/delta_net.py) · [Sparse attention and block selection](../qwentorch/model/sparse_attention.py)

Run `uv run poe test` for the local checks. To compare intermediate activations and logits against the pinned Transformers source with identical random weights, run the optional reference test. The MTP check uses the published fusion equations and Transformers' individual decoder components. [Reference test](../tests/test_decoder_reference.py)

```sh
uv run --locked --with 'transformers @ https://github.com/huggingface/transformers/archive/99072df78023800debf516bf7f37b92ba39ebfeb.tar.gz' --with einops python -m pytest -q tests/test_decoder_reference.py
```

## Run an image and text prompt

`Qwen4ForConditionalGeneration` builds the complete architecture from either preset. Try one normalized, synthetic RGB image with the tiny preset. A 64 × 96 image gives the patch encoder a 4 × 6 grid. The merger combines each 2 × 2 neighborhood, leaving six vectors to insert at six image placeholder IDs. [Vision encoder](../qwentorch/model/vision.py) · [Multimodal forward pass](../qwentorch/model/multimodal.py)

```python
import torch

from qwentorch.model.config import TINY_CONFIG
from qwentorch.model.multimodal import Qwen4ForConditionalGeneration

config = TINY_CONFIG
model = Qwen4ForConditionalGeneration(config).eval()
image = torch.linspace(-1, 1, 3 * 64 * 96).reshape(3, 64, 96)
prompt = [7, config.vision_start_token_id, *([config.image_token_id] * 6), config.vision_end_token_id, 9]
with torch.no_grad():
    output = model(torch.tensor([prompt]), media=[[image]])
print(output.logits.shape)  # [1, 10, 512]
```

The outer `media` sequence follows the batch rows. Within each row, list the images or clips in prompt order. Use an empty list for a text-only row in a mixed batch. An entirely text-only batch can call `model(input_ids)`. The original token IDs still reach the decoder's n-gram embedding after the visual features replace the placeholder embeddings.

Pass normalized floating-point tensors on the model's device. Images have shape `[3, height, width]`, and clips have shape `[frames, 3, height, width]`. Both spatial dimensions must be positive multiples of 32 for the published and tiny presets. A still image fills both time slots of one temporal patch. For an odd-length clip, the encoder repeats the final frame. Each pair of frames supplies its own span of video placeholders, with text or delimiter tokens between spans.

Each visual span gets time, row, and column coordinates on its merged grid. In the example, the two leading tokens occupy positions 0 and 1. The six visual tokens start at position 2, with rows 2 and 3 and columns 2 through 4. The closing delimiter resumes at 5. The [multimodal reference test](../tests/test_multimodal_reference.py) compares image features, clip features, and prompt logits against the pinned Transformers model with identical parameters. Run the reference command above with `tests/test_multimodal_reference.py` to reproduce it.
