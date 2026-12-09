import torch
from torch import Tensor, nn
from torch.nn import functional as F

from qwentorch.model.config import TextConfigType


class RMSNorm(nn.Module):
    def __init__(self, width: int, eps: float, group_size: int | None = None) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(width))
        self.group_size = group_size or width
        self.eps = eps

    def forward(self, inputs: Tensor) -> Tensor:
        groups = inputs.float().unflatten(-1, (-1, self.group_size))
        scaled = groups * torch.rsqrt(groups.square().mean(-1, keepdim=True) + self.eps)
        return (scaled.flatten(-2) * (1 + self.weight.float())).to(inputs.dtype)


class StreamMixer(nn.Module):
    def __init__(self, config: TextConfigType) -> None:
        super().__init__()
        self.count = config.hc_count
        self.width = config.hidden_size
        total_width = self.count * self.width
        self.hc_norm = RMSNorm(total_width, config.rms_norm_eps, self.width)
        self.input_mix_weight_down = nn.Linear(total_width, config.hc_lowrank, bias=False)
        self.input_mix_weight_up = nn.Linear(config.hc_lowrank, total_width, bias=False)

    def forward(self, streams: Tensor) -> tuple[Tensor, Tensor]:
        normalized = self.hc_norm(streams.flatten(-2))
        bottleneck = F.silu(self.input_mix_weight_down(normalized) / self.count)
        gates = self.input_mix_weight_up(bottleneck).sigmoid()
        mixed = (gates * normalized).unflatten(-1, (self.count, self.width)).mean(-2)
        return mixed, normalized


class ResidualConnection(StreamMixer):
    def __init__(self, config: TextConfigType) -> None:
        super().__init__(config)
        self.block_inject_weight = nn.Linear(self.count * self.width, self.count, bias=False)

    def inject(self, streams: Tensor, normalized: Tensor, update: Tensor) -> Tensor:
        gates = 2 * torch.sigmoid(self.block_inject_weight(normalized) / self.count)
        return streams + gates.unsqueeze(-1) * update.unsqueeze(-2)


class RoutedExperts(nn.Module):
    def __init__(self, config: TextConfigType) -> None:
        super().__init__()
        width, inner = config.hidden_size, config.moe_intermediate_size
        self.gate_up_proj = nn.Parameter(torch.empty(config.num_experts, 2 * inner, width, dtype=getattr(torch, config.dtype)))
        self.down_proj = nn.Parameter(torch.empty(config.num_experts, width, inner, dtype=getattr(torch, config.dtype)))
        nn.init.normal_(self.gate_up_proj, std=config.initializer_range)
        nn.init.normal_(self.down_proj, std=config.initializer_range)

    def forward(self, tokens: Tensor, selected: Tensor, weights: Tensor) -> Tensor:
        output = torch.zeros_like(tokens)
        for expert in selected.unique():
            rows, slots = torch.where(selected == expert)
            gate, up = F.linear(tokens[rows], self.gate_up_proj[expert]).chunk(2, dim=-1)
            values = F.linear(F.silu(gate) * up, self.down_proj[expert])
            output.index_add_(0, rows, values * weights[rows, slots, None])
        return output


class SharedExpert(nn.Module):
    def __init__(self, config: TextConfigType) -> None:
        super().__init__()
        width, inner = config.hidden_size, config.shared_expert_intermediate_size
        self.gate_proj = nn.Linear(width, inner, bias=False)
        self.up_proj = nn.Linear(width, inner, bias=False)
        self.down_proj = nn.Linear(inner, width, bias=False)

    def forward(self, tokens: Tensor) -> Tensor:
        return self.down_proj(F.silu(self.gate_proj(tokens)) * self.up_proj(tokens))


class MixtureOfExperts(nn.Module):
    def __init__(self, config: TextConfigType) -> None:
        super().__init__()
        self.top_k = config.num_experts_per_tok
        self.gate = nn.Linear(config.hidden_size, config.num_experts, bias=False)
        self.experts = RoutedExperts(config)
        self.shared_expert = SharedExpert(config)
        self.shared_expert_gate = nn.Linear(config.hidden_size, 1, bias=False)

    def forward(self, inputs: Tensor) -> Tensor:
        tokens = inputs.flatten(0, 1)
        probabilities = self.gate(tokens).float().softmax(dim=-1)
        weights, selected = probabilities.topk(self.top_k, dim=-1)
        weights = (weights / weights.sum(dim=-1, keepdim=True)).to(tokens.dtype)
        shared = self.shared_expert_gate(tokens).sigmoid() * self.shared_expert(tokens)
        return (shared + self.experts(tokens, selected, weights)).reshape_as(inputs)
