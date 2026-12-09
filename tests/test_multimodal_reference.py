"""
Compare image and video features and complete prompt logits with the pinned Transformers model.
"""

import json
from dataclasses import asdict

import pytest
import torch
from torch import Tensor

from qwentorch.model.config import TINY_CONFIG
from qwentorch.model.multimodal import Qwen4ForConditionalGeneration

reference = pytest.importorskip("transformers.models.qwen4_moe.modeling_qwen4_moe")


def _pack_reference_frames(frames: Tensor) -> tuple[Tensor, Tensor]:
    # The upstream processor packs neighboring 2x2 patches together before calling the model.
    config = TINY_CONFIG.vision_config
    temporal, patch, merge = config.temporal_patch_size, config.patch_size, config.spatial_merge_size
    time, channels, height, width = frames.shape
    grid = (time // temporal, height // patch, width // patch)
    patches = frames.reshape(grid[0], temporal, channels, grid[1] // merge, merge, patch, grid[2] // merge, merge, patch)
    packed = patches.permute(0, 3, 6, 4, 7, 2, 1, 5, 8).reshape(-1, channels * temporal * patch**2)
    return packed, torch.tensor([grid])


@torch.no_grad()
def test_image_and_video_match_checkpoint_architecture() -> None:
    torch.manual_seed(12)
    local = Qwen4ForConditionalGeneration(TINY_CONFIG).eval()
    config = reference.Qwen4MoeConfig(**json.loads(json.dumps(asdict(TINY_CONFIG))))
    config._attn_implementation = "eager"
    config._experts_implementation = "eager"
    oracle = reference.Qwen4MoeForConditionalGeneration(config).eval()
    for name, parameter in oracle.named_parameters():
        local_name = name.removeprefix("model.").replace("patch_embed.proj.", "patch_embed.")
        if name == "lm_head.weight":
            local_name = "language_model.lm_head.weight"
        parameter.copy_(local.get_parameter(local_name))

    image = torch.randn(3, 64, 96)
    clip = torch.randn(3, 3, 32, 64)
    image_patches, image_grid = _pack_reference_frames(torch.stack((image, image)))
    clip_patches, clip_grid = _pack_reference_frames(torch.cat((clip, clip[-1:])))
    for pixels, packed, grid in [(image, image_patches, image_grid), (clip, clip_patches, clip_grid)]:
        expected = oracle.model.visual(packed, grid_thw=grid).pooler_output
        torch.testing.assert_close(local.visual(pixels).flatten(0, 2), expected, atol=2e-6, rtol=2e-5)

    ids = torch.tensor(
        [
            [14, 501, *([503] * 6), 502, 8, 501, 504, 504, 502, 61, 501, 504, 504, 502, 7],
            [11, 501, *([503] * 6), 502, *range(11)],
        ]
    )
    modalities = (ids == TINY_CONFIG.image_token_id).int() + 2 * (ids == TINY_CONFIG.video_token_id).int()
    image_grids = image_grid.repeat(2, 1)
    expected = oracle(
        ids,
        pixel_values=torch.cat((image_patches, -image_patches)),
        image_grid_thw=image_grids,
        pixel_values_videos=clip_patches,
        video_grid_thw=clip_grid,
        mm_token_type_ids=modalities,
        use_cache=False,
    )
    expected_positions, _ = oracle.model.get_rope_index(ids, modalities, image_grids, clip_grid)
    positions: list[Tensor] = []
    local.language_model.register_forward_pre_hook(lambda module, args, kwargs: positions.append(kwargs["position_ids"]), with_kwargs=True)
    actual = local(ids, media=[[image, clip], [-image]])
    torch.testing.assert_close(positions[0], expected_positions)
    torch.testing.assert_close(actual.logits, expected.logits, atol=2e-6, rtol=2e-5)
