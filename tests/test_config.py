import hashlib
import json
from dataclasses import asdict
from math import isqrt

import pytest

from qwentorch.model.config import OFFICIAL_CONFIG, TINY_CONFIG, Qwen4ConfigType


def test_official_config_matches_published_fields() -> None:
    # Digest of the pinned config.json after sorting keys and removing JSON whitespace.
    published_digest = "9206ed04506e12887f21ac3edc047c33d063d88d75d1c25a31db37c273b8ad52"
    serialized = json.dumps(asdict(OFFICIAL_CONFIG), sort_keys=True, separators=(",", ":"))
    assert hashlib.sha256(serialized.encode()).hexdigest() == published_digest


@pytest.mark.parametrize("config", [OFFICIAL_CONFIG, TINY_CONFIG], ids=["official", "tiny"])
def test_decoder_topology_and_shapes(config: Qwen4ConfigType) -> None:
    text = config.text_config
    cycle = ("linear_attention", "linear_attention", "linear_attention", "full_attention")
    assert len(text.layer_types) == text.num_hidden_layers
    assert text.layer_types == cycle * (text.num_hidden_layers // text.full_attention_interval)
    assert text.ple_layer_ids == (2,)
    assert text.ple_embed_dim % ((text.ngram_size - 1) * text.heads_per_ngram) == 0
    assert text.hc_count == 4
    assert text.num_attention_heads % text.num_key_value_heads == 0
    assert text.linear_num_value_heads % text.linear_num_key_heads == 0
    assert 1 < text.num_experts_per_tok < text.num_experts
    assert text.indexer_kv_heads == 1
    assert text.indexer_budget % text.indexer_compress_ratio == 0
    assert text.indexer_budget < text.max_position_embeddings
    rotary_width = 2 * sum(text.rope_parameters.mrope_section)
    assert rotary_width == text.head_dim * text.rope_parameters.partial_rotary_factor
    assert rotary_width <= text.indexer_head_dim
    assert text.mtp_num_hidden_layers == text.mtp.num_hidden_layers == 1
    assert text.mtp.layer_types == ("full_attention",)


@pytest.mark.parametrize("config", [OFFICIAL_CONFIG, TINY_CONFIG], ids=["official", "tiny"])
def test_vision_fits_decoder(config: Qwen4ConfigType) -> None:
    vision = config.vision_config
    text = config.text_config
    assert vision.out_hidden_size == text.hidden_size
    assert vision.hidden_size % (4 * vision.num_heads) == 0  # Two axes, each with rotary pairs.
    assert isqrt(vision.num_position_embeddings) ** 2 == vision.num_position_embeddings
    markers = {text.eos_token_id, config.vision_start_token_id, config.vision_end_token_id, config.image_token_id, config.video_token_id}
    assert len(markers) == 5
    assert min(markers) >= 0 and max(markers) < text.vocab_size


def test_tiny_keeps_one_complete_decoder_cycle() -> None:
    assert TINY_CONFIG.text_config.num_hidden_layers == 4
    assert TINY_CONFIG.vision_config.depth == 2
    assert TINY_CONFIG.text_config.ngram_vocab_size_base == 257
    assert TINY_CONFIG.text_config.vocab_size == 512
