import torch
from torch import Tensor, nn
from torch.nn import functional as F

from qwentorch.model.config import TextConfigType
from qwentorch.model.layers import RMSNorm

type RotaryPair = tuple[Tensor, Tensor]


def rotary_embeddings(config: TextConfigType, positions: Tensor, dtype: torch.dtype) -> RotaryPair:
    rotary = config.rope_parameters
    width = int(config.head_dim * rotary.partial_rotary_factor)
    exponent = torch.arange(0, width, 2, device=positions.device, dtype=torch.float32) / width
    angles = positions.unsqueeze(-1).float() * (1 / rotary.rope_theta**exponent)
    # Interleave time, row, and column frequencies. All three coordinates agree for text.
    combined = angles[0].clone()
    for axis in (1, 2):
        slots = slice(axis, 3 * rotary.mrope_section[axis], 3)
        combined[..., slots] = angles[axis, ..., slots]
    phases = torch.cat((combined, combined), dim=-1)
    return phases.cos().to(dtype), phases.sin().to(dtype)


def apply_rotary(inputs: Tensor, rotary: RotaryPair) -> Tensor:
    cosine, sine = rotary
    width = cosine.size(-1)
    rotated, unchanged = inputs[..., :width], inputs[..., width:]
    left, right = rotated.chunk(2, dim=-1)
    shifted = torch.cat((-right, left), dim=-1)
    return torch.cat((rotated * cosine.unsqueeze(-2) + shifted * sine.unsqueeze(-2), unchanged), dim=-1)


class BlockIndexer(nn.Module):
    def __init__(self, config: TextConfigType) -> None:
        super().__init__()
        self.heads = config.indexer_n_heads
        self.width = config.indexer_head_dim
        self.group_size = config.indexer_compress_ratio
        self.group_budget = config.indexer_budget // self.group_size
        self.index_qk_proj = nn.Linear(config.hidden_size, (self.heads + 1) * self.width, bias=False)
        self.q_layernorm = RMSNorm(self.width, config.rms_norm_eps)
        self.k_layernorm = RMSNorm(self.width, config.rms_norm_eps)

    def forward(self, inputs: Tensor, rotary: RotaryPair) -> Tensor:
        length = inputs.size(1)
        query, key = self.index_qk_proj(inputs).split((self.heads * self.width, self.width), dim=-1)
        query = apply_rotary(self.q_layernorm(query.unflatten(-1, (self.heads, self.width))), rotary)
        padded = F.pad(key, (0, 0, 0, -length % self.group_size))
        pooled = padded.unflatten(1, (-1, self.group_size)).float().mean(2).to(key.dtype)
        group_rotary = (rotary[0][:, :: self.group_size], rotary[1][:, :: self.group_size])
        key = apply_rotary(self.k_layernorm(pooled).unsqueeze(-2), group_rotary).squeeze(-2)
        scores = (query.float() @ key.float().transpose(-1, -2).unsqueeze(1)).relu().sum(-2) * self.width**-0.5

        tokens = torch.arange(length, device=inputs.device)
        groups = torch.arange(key.size(1), device=inputs.device)
        complete_count = (tokens + 1) // self.group_size
        complete = groups < complete_count[:, None]
        scores = scores.masked_fill(~complete, -torch.inf)
        selected = scores.topk(min(self.group_budget, groups.numel()), dim=-1).indices
        visible = torch.zeros_like(scores, dtype=torch.bool).scatter_(-1, selected, True) & complete
        # Include the causal portion of the unfinished group in addition to the selected groups.
        token_groups = tokens // self.group_size
        tail = (token_groups == complete_count[:, None]) & (tokens <= tokens[:, None])
        return visible.index_select(-1, token_groups) | tail


class SparseAttention(nn.Module):
    def __init__(self, config: TextConfigType) -> None:
        super().__init__()
        self.config = config
        width, head = config.hidden_size, config.head_dim
        self.q_proj = nn.Linear(width, 2 * config.num_attention_heads * head, bias=config.attention_bias)
        self.k_proj = nn.Linear(width, config.num_key_value_heads * head, bias=config.attention_bias)
        self.v_proj = nn.Linear(width, config.num_key_value_heads * head, bias=config.attention_bias)
        self.o_proj = nn.Linear(config.num_attention_heads * head, width, bias=config.attention_bias)
        self.q_norm = RMSNorm(head, config.rms_norm_eps)
        self.k_norm = RMSNorm(head, config.rms_norm_eps)
        self.indexer = BlockIndexer(config)

    def forward(self, inputs: Tensor, rotary: RotaryPair) -> Tensor:
        head = self.config.head_dim
        repeats = self.config.num_attention_heads // self.config.num_key_value_heads
        query, gate = self.q_proj(inputs).unflatten(-1, (-1, 2 * head)).chunk(2, dim=-1)
        key = self.k_proj(inputs).unflatten(-1, (-1, head))
        query = apply_rotary(self.q_norm(query), rotary).transpose(1, 2)
        key = apply_rotary(self.k_norm(key), rotary).repeat_interleave(repeats, dim=2).transpose(1, 2)
        value = self.v_proj(inputs).unflatten(-1, (-1, head)).repeat_interleave(repeats, dim=2).transpose(1, 2)
        scores = (query @ key.transpose(-1, -2)) * head**-0.5
        visible = self.indexer(inputs, rotary).unsqueeze(1)
        weights = scores.masked_fill(~visible, -torch.inf).softmax(dim=-1, dtype=torch.float32).to(value.dtype)
        weights = F.dropout(weights, p=self.config.attention_dropout, training=self.training)
        attended = (weights @ value).transpose(1, 2) * gate.sigmoid()
        return self.o_proj(attended.flatten(-2))
