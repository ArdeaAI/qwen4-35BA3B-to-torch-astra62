import pytest
import torch

from qwentorch.model.config import OFFICIAL_CONFIG, TINY_CONFIG
from qwentorch.model.multimodal import Qwen4ForConditionalGeneration


def test_image_conditions_only_its_prompt_and_receives_gradients() -> None:
    torch.manual_seed(11)
    model = Qwen4ForConditionalGeneration(TINY_CONFIG)
    image = torch.randn(3, 64, 96, requires_grad=True)
    ids = torch.tensor([[5, 501, *([503] * 6), 502, 9], list(range(10))])
    original = model(ids, media=[[image], []], predict_multiple_tokens=True)
    with torch.no_grad():
        changed = model(ids, media=[[-image], []])
        text_only = model(ids[1:]).logits
    torch.testing.assert_close(original.logits[1:], text_only)
    torch.testing.assert_close(original.logits[0, :2], changed.logits[0, :2])
    assert not torch.allclose(original.logits[0, -1], changed.logits[0, -1])
    assert original.mtp_logits is not None and original.mtp_logits.shape == (2, 9, 512)
    original.logits[0, -1].square().mean().backward()
    for gradient in (image.grad, model.visual.patch_embed.weight.grad, model.visual.merger.linear_fc2.weight.grad):
        assert gradient is not None and torch.isfinite(gradient).all() and gradient.abs().sum() > 0


def test_text_only_uses_the_language_decoder() -> None:
    model = Qwen4ForConditionalGeneration(TINY_CONFIG).eval()
    ids = torch.tensor([[4, 12, 7]])
    with torch.no_grad():
        actual = model(ids, predict_multiple_tokens=True)
        expected = model.language_model(ids, predict_multiple_tokens=True)
    torch.testing.assert_close(actual.logits, expected.logits, rtol=0, atol=0)
    torch.testing.assert_close(actual.mtp_logits, expected.mtp_logits, rtol=0, atol=0)


def test_temporal_patches_are_independent_in_the_vision_encoder() -> None:
    model = Qwen4ForConditionalGeneration(TINY_CONFIG).eval()
    video = torch.randn(3, 3, 32, 64)
    with torch.no_grad():
        features = model.visual(video)
        final_frame = model.visual(video[-1])
        changed = video.clone()
        changed[2].zero_()
        changed_features = model.visual(changed)
    assert features.shape == (2, 1, 2, 64)
    torch.testing.assert_close(features[1:], final_frame)
    torch.testing.assert_close(features[0], changed_features[0])
    assert not torch.allclose(features[1], changed_features[1])


def test_rejects_mismatched_visual_inputs() -> None:
    model = Qwen4ForConditionalGeneration(TINY_CONFIG)
    image = torch.zeros(3, 32, 64)
    ids = torch.tensor([[11, 503, 503, 12]])
    with pytest.raises(ValueError, match="missing"):
        model(ids)
    with pytest.raises(ValueError, match="placeholder"):
        model(torch.tensor([[11, 503, 12]]), media=[[image]])
    with pytest.raises(ValueError, match="unused"):
        model(ids, media=[[image, image]])
    with pytest.raises(ValueError, match="modality"):
        model(ids, media=[[image.unsqueeze(0)]])
    with pytest.raises(ValueError, match="row"):
        model(ids, media=[])
    with pytest.raises(ValueError, match="multiple"):
        model.visual(image[:, :, :-1])
    with pytest.raises(ValueError, match="floating"):
        model.visual(image.byte())


def test_official_multimodal_dimensions() -> None:
    with torch.device("meta"):
        model = Qwen4ForConditionalGeneration(OFFICIAL_CONFIG)
    assert len(model.visual.blocks) == 27
    assert len(model.language_model.layers) == 40
    assert model.visual.patch_embed.weight.shape == (1152, 3, 2, 16, 16)
    assert model.visual.pos_embed.weight.shape == (2304, 1152)
    assert model.visual.merger.linear_fc2.weight.shape == (2048, 4608)
    assert model.visual.merger.linear_fc2.weight.dtype == model.language_model.embed_tokens.weight.dtype == torch.bfloat16
    assert sum(parameter.numel() for parameter in model.parameters()) == 56_823_261_808
