import torch
from torch import Tensor, nn
from torch.nn import functional as F

from qwentorch.model.config import TextConfigType


def _unit_vectors(inputs: Tensor) -> Tensor:
    inputs = inputs.float()
    return inputs * torch.rsqrt(inputs.square().sum(dim=-1, keepdim=True) + 1e-6)


def recurrent_delta_rule(query: Tensor, key: Tensor, value: Tensor, decay: Tensor, beta: Tensor) -> Tensor:
    outputs, _ = _delta_scan(query, key, value, decay, beta, None)
    return outputs


def _delta_scan(query: Tensor, key: Tensor, value: Tensor, decay: Tensor, beta: Tensor, initial_state: Tensor | None) -> tuple[Tensor, Tensor]:
    batch, length, value_heads, value_width = value.shape
    key_width = key.size(-1)
    repeats = value_heads // key.size(2)
    key = _unit_vectors(key).repeat_interleave(repeats, dim=2)
    query = _unit_vectors(query).repeat_interleave(repeats, dim=2) * key_width**-0.5
    shape = (batch, value_heads, key_width, value_width)
    if initial_state is None:
        memory = torch.zeros(shape, device=value.device, dtype=torch.float32)
    elif initial_state.shape == shape and initial_state.device == value.device and initial_state.dtype == torch.float32:
        memory = initial_state
    else:
        raise ValueError(f"Expected a float32 DeltaNet matrix of shape {shape} on {value.device}")
    outputs = []
    for step in range(length):
        key_column = key[:, step].unsqueeze(-1)
        memory = memory * decay[:, step, :, None, None]
        recalled = (memory * key_column).sum(-2)
        correction = (value[:, step].float() - recalled) * beta[:, step, :, None]
        memory = memory + key_column * correction.unsqueeze(-2)
        outputs.append((memory * query[:, step].unsqueeze(-1)).sum(-2))
    return torch.stack(outputs, dim=1).to(value.dtype), memory


class GatedRMSNorm(nn.Module):
    def __init__(self, width: int, eps: float) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(width))
        self.eps = eps

    def forward(self, values: Tensor, gate: Tensor) -> Tensor:
        normalized = F.rms_norm(values.float(), (values.size(-1),), eps=self.eps).to(values.dtype)
        return (normalized * self.weight * gate.float().sigmoid()).to(values.dtype)


class GatedDeltaNet(nn.Module):
    def __init__(self, config: TextConfigType) -> None:
        super().__init__()
        self.config = config
        width = config.hidden_size
        self.key_size = config.linear_num_key_heads * config.linear_key_head_dim
        self.value_size = config.linear_num_value_heads * config.linear_value_head_dim
        packed_size = 2 * self.key_size + self.value_size
        self.in_proj_qkv = nn.Linear(width, packed_size, bias=False)
        self.conv1d = nn.Conv1d(packed_size, packed_size, config.linear_conv_kernel_dim, groups=packed_size, bias=False)
        self.in_proj_a = nn.Linear(width, config.linear_num_value_heads, bias=False)
        self.in_proj_b = nn.Linear(width, config.linear_num_value_heads, bias=False)
        self.in_proj_z = nn.Linear(width, self.value_size, bias=False)
        self.A_log = nn.Parameter(torch.empty(config.linear_num_value_heads).uniform_(0.01, 16).log())
        self.dt_bias = nn.Parameter(torch.ones(config.linear_num_value_heads))
        self.norm = GatedRMSNorm(config.linear_value_head_dim, config.rms_norm_eps)
        self.out_proj = nn.Linear(self.value_size, width, bias=False)

    def forward(self, inputs: Tensor) -> Tensor:
        output, _ = self.forward_with_memory(inputs)
        return output

    def forward_with_memory(self, inputs: Tensor, memory: Tensor | None = None) -> tuple[Tensor, Tensor]:
        packed = self.in_proj_qkv(inputs).transpose(1, 2)
        padded = F.pad(packed, (self.config.linear_conv_kernel_dim - 1, 0))
        convolved = F.silu(self.conv1d(padded)).transpose(1, 2)
        query, key, value = convolved.split((self.key_size, self.key_size, self.value_size), dim=-1)
        key_shape = (self.config.linear_num_key_heads, self.config.linear_key_head_dim)
        value_shape = (self.config.linear_num_value_heads, self.config.linear_value_head_dim)
        rate = self.A_log.float().exp() * F.softplus(self.in_proj_a(inputs).float() + self.dt_bias)
        updated, final_memory = _delta_scan(
            query.unflatten(-1, key_shape),
            key.unflatten(-1, key_shape),
            value.unflatten(-1, value_shape),
            (-rate).exp(),
            self.in_proj_b(inputs).sigmoid(),
            memory,
        )
        gate = self.in_proj_z(inputs).unflatten(-1, value_shape)
        return self.out_proj(self.norm(updated, gate).flatten(-2)), final_memory
