import math
from itertools import accumulate, count, islice

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from qwentorch.model.config import TextConfigType
from qwentorch.model.layers import RMSNorm


def _hash_multipliers(config: TextConfigType, ple_index: int) -> list[int]:
    # SplitMix64 with Qwen's fixed seed. Odd multipliers keep all bits of a token ID.
    mask = (1 << 64) - 1
    step = 0x9E3779B97F4A7C15
    limit = ((1 << 63) - 1) // config.vocab_size // 2
    multipliers = []
    for offset in range(config.ngram_size):
        value = (1234 + 10007 * ple_index + (offset + 2) * step) & mask
        value = ((value ^ (value >> 30)) * 0xBF58476D1CE4E5B9) & mask
        value = ((value ^ (value >> 27)) * 0x94D049BB133111EB) & mask
        multipliers.append(2 * ((value ^ (value >> 31)) % limit) + 1)
    return multipliers


class NGramEmbedding(nn.Module):
    def __init__(self, config: TextConfigType, ple_index: int) -> None:
        super().__init__()
        self.config = config
        head_count = (config.ngram_size - 1) * config.heads_per_ngram
        primes = (n for n in count(max(2, config.ngram_vocab_size_base)) if all(n % divisor for divisor in range(2, math.isqrt(n) + 1)))
        sizes = list(islice(primes, ple_index * head_count, (ple_index + 1) * head_count))
        self.ngram_heads_vocab_sizes = nn.Buffer(torch.tensor(sizes))
        self.ngram_heads_offsets = nn.Buffer(torch.tensor(list(accumulate(sizes, initial=0))[:-1]))
        self.layer_multipliers = nn.Buffer(torch.tensor(_hash_multipliers(config, ple_index)))
        divisor = config.make_ngram_vocab_size_divisible_by
        rows = math.ceil(sum(sizes) / divisor) * divisor
        self.ngram_embedding = nn.Embedding(rows, config.ple_embed_dim // head_count, dtype=getattr(torch, config.dtype))

    def forward(self, input_ids: Tensor) -> Tensor:
        eos = self.config.eos_token_id
        previous = input_ids
        mixed = input_ids * self.layer_multipliers[0]
        indices = []
        for offset in range(1, self.config.ngram_size):
            # Once a shift encounters EOS, all older IDs for that position become EOS.
            previous = F.pad(torch.where(input_ids == eos, eos, previous)[:, :-1], (1, 0), value=eos)
            mixed = mixed ^ (previous * self.layer_multipliers[offset])
            heads = slice((offset - 1) * self.config.heads_per_ngram, offset * self.config.heads_per_ngram)
            indices.append(mixed.unsqueeze(-1) % self.ngram_heads_vocab_sizes[heads] + self.ngram_heads_offsets[heads])
        return self.ngram_embedding(torch.cat(indices, dim=-1)).flatten(-2)


class PerLayerEmbedding(nn.Module):
    def __init__(self, config: TextConfigType, ple_index: int) -> None:
        super().__init__()
        width = config.hidden_size
        total = config.hc_count * width
        self.ple_embedding = NGramEmbedding(config, ple_index)
        self.key_proj = nn.Linear(config.ple_embed_dim, total, bias=False)
        self.value_proj = nn.Linear(config.ple_embed_dim, width, bias=False)
        self.norm_key = RMSNorm(total, config.rms_norm_eps, width)
        self.norm_query = RMSNorm(total, config.rms_norm_eps, width)
        self.norm_conv = RMSNorm(total, config.rms_norm_eps, width)
        self.left_padding = (config.ple_conv_kernel_size - 1) * config.ngram_size
        self.conv1d = nn.Conv1d(total, total, config.ple_conv_kernel_size, dilation=config.ngram_size, groups=total, bias=False)

    def forward(self, streams: Tensor, input_ids: Tensor) -> Tensor:
        features = self.ple_embedding(input_ids)
        key = self.norm_key(self.key_proj(features)).reshape_as(streams)
        query = self.norm_query(streams.flatten(-2)).reshape_as(streams)
        score = (query * key).sum(dim=-1, keepdim=True) * streams.size(-1) ** -0.5
        gate = (score.sign() * score.abs().clamp_min(1e-6).sqrt()).sigmoid()
        values = gate * self.value_proj(features).unsqueeze(-2)
        normalized = self.norm_conv(values.flatten(-2)).transpose(1, 2)
        local = F.silu(self.conv1d(F.pad(normalized, (self.left_padding, 0))))
        return values + local.transpose(1, 2).reshape_as(streams)
