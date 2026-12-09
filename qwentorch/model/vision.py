import math
from collections import OrderedDict

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from qwentorch.model.config import VisionConfigType
from qwentorch.model.sparse_attention import RotaryPair, apply_rotary


def _spatial_rotary(height: int, width: int, head_dim: int, device: torch.device) -> RotaryPair:
    rows, columns = torch.meshgrid(torch.arange(height, device=device), torch.arange(width, device=device), indexing="ij")
    coords = torch.stack((rows, columns), dim=-1).reshape(-1, 2, 1)
    # Each spatial axis owns half the head, with one frequency per rotary pair.
    frequencies = 1 / 10_000 ** (torch.arange(0, head_dim // 2, 2, device=device, dtype=torch.float32) / (head_dim // 2))
    angles = (coords * frequencies).flatten(1).repeat(1, 2)
    return angles.cos(), angles.sin()


class VisionAttention(nn.Module):
    def __init__(self, config: VisionConfigType) -> None:
        super().__init__()
        self.num_heads = config.num_heads
        self.qkv = nn.Linear(config.hidden_size, 3 * config.hidden_size)
        self.proj = nn.Linear(config.hidden_size, config.hidden_size)

    def forward(self, patches: Tensor, rotary: RotaryPair) -> Tensor:
        query, key, value = self.qkv(patches).unflatten(-1, (3, self.num_heads, -1)).unbind(dim=2)
        query = apply_rotary(query.float(), rotary).to(value.dtype)
        key = apply_rotary(key.float(), rotary).to(value.dtype)
        # Time groups are batch entries here. Each attends to its entire spatial grid.
        attended = F.scaled_dot_product_attention(query.transpose(1, 2), key.transpose(1, 2), value.transpose(1, 2))
        return self.proj(attended.transpose(1, 2).flatten(-2))


class VisionBlock(nn.Module):
    def __init__(self, config: VisionConfigType) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(config.hidden_size, eps=1e-6)
        self.norm2 = nn.LayerNorm(config.hidden_size, eps=1e-6)
        self.attn = VisionAttention(config)
        self.mlp = nn.Sequential(
            OrderedDict(
                linear_fc1=nn.Linear(config.hidden_size, config.intermediate_size),
                act_fn=nn.GELU(approximate="tanh"),
                linear_fc2=nn.Linear(config.intermediate_size, config.hidden_size),
            )
        )

    def forward(self, patches: Tensor, rotary: RotaryPair) -> Tensor:
        patches = patches + self.attn(self.norm1(patches), rotary)
        return patches + self.mlp(self.norm2(patches))


class PatchMerger(nn.Module):
    def __init__(self, config: VisionConfigType) -> None:
        super().__init__()
        self.merge = config.spatial_merge_size
        group_width = self.merge**2 * config.hidden_size
        self.norm = nn.LayerNorm(config.hidden_size, eps=1e-6)
        self.linear_fc1 = nn.Linear(group_width, group_width)
        self.linear_fc2 = nn.Linear(group_width, config.out_hidden_size)

    def forward(self, patches: Tensor) -> Tensor:
        time, height, width, channels = patches.shape
        grouped = self.norm(patches).reshape(time, height // self.merge, self.merge, width // self.merge, self.merge, channels)
        # Concatenate neighboring patches in row-major order within each merge block.
        grouped = grouped.transpose(2, 3).flatten(3)
        return self.linear_fc2(F.gelu(self.linear_fc1(grouped)))


class VisionEncoder(nn.Module):
    def __init__(self, config: VisionConfigType, *, dtype: torch.dtype) -> None:
        super().__init__()
        self.config = config
        patch = (config.temporal_patch_size, config.patch_size, config.patch_size)
        self.patch_embed = nn.Conv3d(config.in_channels, config.hidden_size, kernel_size=patch, stride=patch, dtype=dtype)
        self.pos_embed = nn.Embedding(config.num_position_embeddings, config.hidden_size, dtype=dtype)
        self.blocks = nn.ModuleList([VisionBlock(config).to(dtype=dtype) for _ in range(config.depth)])
        self.merger = PatchMerger(config).to(dtype=dtype)
        for module in self.modules():
            if isinstance(module, (nn.Linear, nn.Conv3d, nn.Embedding)):
                nn.init.normal_(module.weight, std=config.initializer_range)
                if isinstance(module, (nn.Linear, nn.Conv3d)) and module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(self, pixels: Tensor) -> Tensor:
        """
        Encode a normalized RGB image [C, H, W] or clip [frames, C, H, W].

        Returns:
            Features shaped [temporal groups, merged rows, merged columns, decoder width].
        """
        if pixels.ndim == 3:
            pixels = pixels.unsqueeze(0)
        if pixels.ndim != 4 or pixels.size(1) != self.config.in_channels or pixels.size(0) == 0:
            raise ValueError("Expected a channel-first RGB image or a nonempty clip of RGB frames")
        if not pixels.is_floating_point():
            raise ValueError("Expected normalized floating-point pixels")
        multiple = self.config.patch_size * self.config.spatial_merge_size
        if any(size == 0 or size % multiple for size in pixels.shape[-2:]):
            raise ValueError(f"Image height and width must each be a positive multiple of {multiple}")
        if missing := -pixels.size(0) % self.config.temporal_patch_size:
            pixels = torch.cat((pixels, pixels[-1:].expand(missing, -1, -1, -1)))
        volume = pixels.transpose(0, 1).unsqueeze(0).to(dtype=self.patch_embed.weight.dtype)
        patches = self.patch_embed(volume).squeeze(0).permute(1, 2, 3, 0)
        _, height, width, _ = patches.shape

        side = math.isqrt(self.config.num_position_embeddings)
        table = self.pos_embed.weight.T.reshape(1, self.config.hidden_size, side, side)
        spatial = F.interpolate(table.float(), size=(height, width), mode="bilinear", align_corners=True)
        patches = (patches + spatial[0].permute(1, 2, 0).to(patches.dtype)).flatten(1, 2)
        rotary = _spatial_rotary(height, width, self.config.hidden_size // self.config.num_heads, pixels.device)
        for block in self.blocks:
            patches = block(patches, rotary)
        return self.merger(patches.unflatten(1, (height, width)))
