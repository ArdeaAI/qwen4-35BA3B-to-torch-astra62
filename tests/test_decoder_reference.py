"""
Optional numerical comparison with the Transformers revision pinned in docs/architecture.md.
"""

import json
from collections.abc import Callable
from copy import deepcopy
from dataclasses import asdict

import pytest
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from qwentorch.model.config import TINY_CONFIG
from qwentorch.model.decoder import Qwen4LanguageModel

reference = pytest.importorskip("transformers.models.qwen4_moe.modeling_qwen4_moe")


def _capture(module: nn.Module, names: list[str]) -> dict[str, Tensor]:
    outputs: dict[str, Tensor] = {}

    def record(name: str) -> Callable[..., None]:
        def hook(_module: nn.Module, _args: tuple[object, ...], output: Tensor | tuple[Tensor, ...]) -> None:
            outputs[name] = output[0] if isinstance(output, tuple) else output

        return hook

    for name in names:
        module.get_submodule(name).register_forward_hook(record(name))
    return outputs


@torch.no_grad()
def test_tiny_decoder_matches_reference() -> None:
    torch.manual_seed(42)
    config = TINY_CONFIG.text_config
    local = Qwen4LanguageModel(config).eval()
    # Exercise the dilated convolution, whose training initialization is zero.
    local.get_parameter("layers.1.ple.conv1d.weight").normal_(std=0.03)
    ref_config = reference.Qwen4MoeTextConfig(**json.loads(json.dumps(asdict(config))))
    ref_config._attn_implementation = "eager"
    ref_config._experts_implementation = "eager"
    oracle = reference.Qwen4MoeForCausalLM(ref_config).eval()
    parameters = {name.removeprefix("model."): param for name, param in oracle.named_parameters()}
    assert parameters.keys() == {name for name, _ in local.named_parameters() if not name.startswith("mtp.")}
    for name, param in parameters.items():
        param.copy_(local.get_parameter(name))

    names = ["layers.0.linear_attn", "layers.0.mlp", "layers.1.ple", "layers.3.self_attn", *[f"layers.{i}" for i in range(4)]]
    actual = _capture(local, names)
    expected = _capture(oracle.model, names)
    ids = torch.randint(0, config.vocab_size, (2, 31))
    ids[0, 8:10] = config.eos_token_id
    # Distinct rotary axes exercise the same interface that image embeddings will use.
    positions = torch.arange(31).expand(3, 2, -1).clone()
    positions[1] //= 2
    positions[2] %= 7
    result = local(ids, position_ids=positions, predict_multiple_tokens=True)
    ref_logits = oracle(ids, position_ids=positions, use_cache=False).logits
    for name in names:
        torch.testing.assert_close(actual[name].reshape_as(expected[name]), expected[name], atol=2e-6, rtol=2e-5, msg=lambda error: f"{name}\n{error}")
    torch.testing.assert_close(result.logits, ref_logits, atol=2e-6, rtol=2e-5)

    # Transformers exposes the MTP components separately. Assemble its sparse block and
    # final mixer around the two input projections specified in the pinned SGLang forward.
    mtp = local.mtp
    block = deepcopy(oracle.model.layers[-1])
    block.load_state_dict(mtp.layers[0].state_dict())
    mixer = deepcopy(oracle.model.hyper_connection_mixer)
    mixer.load_state_dict(mtp.hyper_connection_mixer.state_dict())
    streams = expected["layers.3"][:, :-1]
    tokens = oracle.model.embed_tokens(ids[:, 1:])
    streams = F.rms_norm(streams, (streams.size(-1),), 1 + mtp.pre_fc_norm_hidden.weight, config.rms_norm_eps)
    tokens = F.rms_norm(tokens, (config.hidden_size,), 1 + mtp.pre_fc_norm_embedding.weight, config.rms_norm_eps)
    fused = F.linear(streams.unflatten(-1, (config.hc_count, config.hidden_size)), mtp.fc_hidden.weight)
    fused = fused + F.linear(tokens, mtp.fc_embedding.weight).unsqueeze(-2)
    rotary = oracle.model.rotary_emb(tokens, positions[..., 1:])
    counts = torch.arange(tokens.size(1) + 1).expand(tokens.size(0), -1).contiguous()
    predicted = block(fused.flatten(-2), position_embeddings=rotary, attention_mask=counts)
    torch.testing.assert_close(result.mtp_logits, oracle.lm_head(mixer(predicted)), atol=2e-6, rtol=2e-5)
