"""
Published Qwen4-35B-A3B dimensions and a smaller preset for the same model.

Field names follow the checkpoint's config.json. Constructing either preset allocates no tensors.
"""

from dataclasses import dataclass, replace
from typing import Literal

type LayerType = Literal["linear_attention", "full_attention"]

# The checkpoint calls Qwen Sparse Attention "full_attention".
_DECODER_CYCLE: tuple[LayerType, ...] = ("linear_attention", "linear_attention", "linear_attention", "full_attention")


@dataclass(frozen=True, kw_only=True)
class RopeConfigType:
    rope_type: str = "default"
    rope_theta: int = 10_000_000
    partial_rotary_factor: float = 0.25
    mrope_interleaved: bool = True
    mrope_section: tuple[int, int, int] = (11, 11, 10)


@dataclass(frozen=True, kw_only=True)
class MtpConfigType:
    hybrid: bool = True
    num_hidden_layers: int = 1
    layer_types: tuple[LayerType, ...] = ("full_attention",)
    rope_theta: int = 10_000_000
    mtp_use_hidden_state_from_layer: int | None = None


@dataclass(frozen=True, kw_only=True)
class TextConfigType:
    model_type: str = "qwen4_moe_text"
    vocab_size: int = 248_320
    bos_token_id: int = 248_044
    eos_token_id: int = 248_044
    pad_token_id: int | None = None
    hidden_size: int = 2048
    num_hidden_layers: int = 40
    full_attention_interval: int = 4
    layer_types: tuple[LayerType, ...] = _DECODER_CYCLE * 10
    max_position_embeddings: int = 1_048_576
    hidden_act: str = "silu"
    rms_norm_eps: float = 1e-6
    initializer_range: float = 0.02
    dtype: str = "bfloat16"
    use_cache: bool = True
    tie_word_embeddings: bool = False

    # Gated DeltaNet
    linear_num_key_heads: int = 16
    linear_num_value_heads: int = 32
    linear_key_head_dim: int = 128
    linear_value_head_dim: int = 128
    linear_conv_kernel_dim: int = 4
    output_gate_type: str = "sigmoid"
    mamba_ssm_dtype: str = "float32"

    # Qwen Sparse Attention and its block indexer
    num_attention_heads: int = 16
    num_key_value_heads: int = 2
    head_dim: int = 256
    attention_bias: bool = False
    attention_dropout: float = 0.0
    indexer_n_heads: int = 4
    indexer_kv_heads: int = 1
    indexer_head_dim: int = 128
    indexer_compress_ratio: int = 4
    indexer_budget: int = 2048
    partial_rotary_factor: float = 0.25
    rope_parameters: RopeConfigType = RopeConfigType()

    # Residual streams and mixture of experts
    hc_count: int = 4
    hc_lowrank: int = 256
    num_experts: int = 256
    num_experts_per_tok: int = 8
    moe_intermediate_size: int = 512
    shared_expert_intermediate_size: int = 512
    output_router_logits: bool = False
    router_aux_loss_coef: float = 0.001

    # Per-layer embedding (PLE) uses one-based decoder layer numbers.
    ple_layer_ids: tuple[int, ...] = (2,)
    ple_embed_dim: int = 2048
    ple_conv_kernel_size: int = 4
    ngram_size: int = 3
    heads_per_ngram: int = 8
    ngram_vocab_size_base: int = 10_000_000
    make_ngram_vocab_size_divisible_by: int = 512
    split_ngram_parts: int = 128

    mtp: MtpConfigType = MtpConfigType()
    mtp_num_hidden_layers: int = 1
    mtp_use_dedicated_embeddings: bool = False


@dataclass(frozen=True, kw_only=True)
class VisionConfigType:
    model_type: str = "qwen4_moe_vision"
    in_channels: int = 3
    patch_size: int = 16
    temporal_patch_size: int = 2
    spatial_merge_size: int = 2
    num_position_embeddings: int = 2304
    depth: int = 27
    hidden_size: int = 1152
    num_heads: int = 16
    intermediate_size: int = 4304
    hidden_act: str = "gelu_pytorch_tanh"
    initializer_range: float = 0.02
    out_hidden_size: int = 2048
    deepstack_visual_indexes: tuple[int, ...] = ()


@dataclass(frozen=True, kw_only=True)
class Qwen4ConfigType:
    architectures: tuple[str, ...] = ("Qwen4MoeForConditionalGeneration",)
    model_type: str = "qwen4_moe"
    transformers_version: str = "5.26.0.dev0"
    language_model_only: bool = False
    tie_word_embeddings: bool = False
    image_token_id: int = 248_056
    video_token_id: int = 248_057
    vision_start_token_id: int = 248_053
    vision_end_token_id: int = 248_054
    text_config: TextConfigType = TextConfigType()
    vision_config: VisionConfigType = VisionConfigType()


OFFICIAL_CONFIG = Qwen4ConfigType()

TINY_CONFIG = replace(
    OFFICIAL_CONFIG,
    vision_start_token_id=501,
    vision_end_token_id=502,
    image_token_id=503,
    video_token_id=504,
    text_config=replace(
        OFFICIAL_CONFIG.text_config,
        vocab_size=512,
        bos_token_id=500,
        eos_token_id=500,
        hidden_size=64,
        num_hidden_layers=len(_DECODER_CYCLE),
        layer_types=_DECODER_CYCLE,
        max_position_embeddings=128,
        dtype="float32",
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        num_attention_heads=4,
        num_key_value_heads=1,
        head_dim=32,
        indexer_head_dim=16,
        indexer_budget=16,
        rope_parameters=replace(OFFICIAL_CONFIG.text_config.rope_parameters, mrope_section=(2, 1, 1)),
        hc_lowrank=8,
        num_experts=8,
        num_experts_per_tok=2,
        moe_intermediate_size=32,
        shared_expert_intermediate_size=32,
        ple_embed_dim=64,
        ngram_vocab_size_base=257,
    ),
    vision_config=replace(
        OFFICIAL_CONFIG.vision_config,
        num_position_embeddings=64,
        depth=2,
        hidden_size=32,
        num_heads=4,
        intermediate_size=64,
        out_hidden_size=64,
    ),
)
