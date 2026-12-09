import pytest
import torch

from qwentorch.model.config import OFFICIAL_CONFIG, TINY_CONFIG
from qwentorch.model.decoder import Qwen4LanguageModel
from qwentorch.model.sparse_attention import BlockIndexer, rotary_embeddings


def test_causal_predictions_and_teacher_forced_mtp() -> None:
    torch.manual_seed(7)
    config = TINY_CONFIG.text_config
    model = Qwen4LanguageModel(config).eval()
    ids = torch.randint(0, config.vocab_size, (2, 29))
    changed = ids.clone()
    changed[:, 21:] = (changed[:, 21:] + 1) % config.vocab_size
    with torch.no_grad():
        original = model(ids, predict_multiple_tokens=True)
        modified = model(changed, predict_multiple_tokens=True)
        assert model(ids[:, :1], predict_multiple_tokens=True).mtp_logits.shape == (2, 0, 512)
    assert original.logits.shape == (2, 29, 512)
    assert original.mtp_logits.shape == (2, 28, 512)
    torch.testing.assert_close(original.logits[:, :21], modified.logits[:, :21])
    torch.testing.assert_close(original.mtp_logits[:, :20], modified.mtp_logits[:, :20])
    assert not torch.allclose(original.logits[:, 21:], modified.logits[:, 21:])


def test_both_heads_backpropagate_to_decoder() -> None:
    model = Qwen4LanguageModel(TINY_CONFIG.text_config)
    ids = torch.tensor([[1, 12, 500, 9, 5, 18, 3, 7]])
    output = model(ids, predict_multiple_tokens=True)
    (output.logits.square().mean() + output.mtp_logits.square().mean()).backward()
    for name in ("embed_tokens.weight", "layers.0.linear_attn.in_proj_qkv.weight", "mtp.fc_hidden.weight", "lm_head.weight"):
        param = model.get_parameter(name)
        assert param.grad is not None
        assert torch.isfinite(param.grad).all() and param.grad.abs().sum() > 0


def test_sparse_attention_budget_and_current_tail() -> None:
    config = TINY_CONFIG.text_config
    indexer = BlockIndexer(config)
    with torch.no_grad():
        indexer.index_qk_proj.weight.zero_()
        inputs = torch.ones(1, 29, config.hidden_size)
        positions = torch.arange(29).expand(3, 1, -1)
        visible = indexer(inputs, rotary_embeddings(config, positions, inputs.dtype))
    assert not visible.triu(diagonal=1).any()
    past_blocks = visible[0, 25, :24].view(6, 4)
    assert torch.equal(past_blocks.any(dim=1), past_blocks.all(dim=1))
    assert past_blocks.sum() == config.indexer_budget
    assert visible[0, 25, 24:26].all()


def test_official_topology_without_allocating_weights() -> None:
    with torch.device("meta"):
        model = Qwen4LanguageModel(OFFICIAL_CONFIG.text_config)
    assert len(model.layers) == 40
    assert model.lm_head.weight.shape == (248_320, 2048)
    assert model.lm_head.weight.dtype == torch.bfloat16
    assert model.layers[1].ple is not None
    assert sum(layer.self_attn is not None for layer in model.layers) == 10
    assert model.mtp.layers[0].self_attn is not None


def test_embedding_input_preserves_original_ids_for_ngrams() -> None:
    model = Qwen4LanguageModel(TINY_CONFIG.text_config).eval()
    ids = torch.tensor([[1, 2, 3, 4, 5, 6]])
    with torch.no_grad():
        embeddings = model.embed_tokens(ids)
        output = model(ids, inputs_embeds=embeddings)
        torch.testing.assert_close(output.logits, model(ids).logits)
        assert output.mtp_logits is None
        assert not torch.allclose(output.logits, model(ids + 1, inputs_embeds=embeddings).logits)


def test_invalid_decoder_inputs() -> None:
    model = Qwen4LanguageModel(TINY_CONFIG.text_config)
    for ids in (torch.empty(1, 0, dtype=torch.long), torch.zeros(1, 129, dtype=torch.long), torch.zeros(3)):
        with pytest.raises(ValueError):
            model(ids)
