from dataclasses import dataclass
from typing import cast

import torch
from torch import Tensor, nn

from qwentorch.model.config import LayerType, TextConfigType
from qwentorch.model.delta_net import GatedDeltaNet
from qwentorch.model.layers import MixtureOfExperts, ResidualConnection, RMSNorm, StreamMixer
from qwentorch.model.ngram import PerLayerEmbedding
from qwentorch.model.sparse_attention import RotaryPair, SparseAttention, rotary_embeddings

type DeltaMemory = tuple[Tensor, ...]


@dataclass(frozen=True)
class DecoderOutputType:
    logits: Tensor
    mtp_logits: Tensor | None
    memory: DeltaMemory | None = None


class DecoderBlock(nn.Module):
    def __init__(self, config: TextConfigType, kind: LayerType, ple_index: int | None = None) -> None:
        super().__init__()
        self.linear_attn = GatedDeltaNet(config) if kind == "linear_attention" else None
        self.self_attn = SparseAttention(config) if kind == "full_attention" else None
        self.ple = PerLayerEmbedding(config, ple_index) if ple_index is not None else None
        self.attn_hyper_connection = ResidualConnection(config)
        self.mlp_hyper_connection = ResidualConnection(config)
        self.mlp = MixtureOfExperts(config)

    def forward(self, streams: Tensor, input_ids: Tensor, rotary: RotaryPair) -> Tensor:
        streams, _ = self._apply_block(streams, input_ids, rotary, None, False)
        return streams

    def forward_with_memory(self, streams: Tensor, input_ids: Tensor, rotary: RotaryPair, memory: Tensor | None) -> tuple[Tensor, Tensor | None]:
        return self._apply_block(streams, input_ids, rotary, memory, True)

    def _apply_block(self, streams: Tensor, input_ids: Tensor, rotary: RotaryPair, memory: Tensor | None, carry: bool) -> tuple[Tensor, Tensor | None]:
        if self.ple is not None:
            streams = streams + self.ple(streams, input_ids)
        mixed, normalized = self.attn_hyper_connection(streams)
        if self.linear_attn is not None:
            if carry:
                attended, memory = self.linear_attn.forward_with_memory(mixed, memory)
            else:
                attended = self.linear_attn(mixed)
        else:
            assert self.self_attn is not None
            attended = self.self_attn(mixed, rotary)
        streams = self.attn_hyper_connection.inject(streams, normalized, attended)
        mixed, normalized = self.mlp_hyper_connection(streams)
        return self.mlp_hyper_connection.inject(streams, normalized, self.mlp(mixed)), memory


class MultiTokenPredictor(nn.Module):
    def __init__(self, config: TextConfigType) -> None:
        super().__init__()
        width = config.hidden_size
        self.pre_fc_norm_hidden = RMSNorm(config.hc_count * width, config.rms_norm_eps)
        self.pre_fc_norm_embedding = RMSNorm(width, config.rms_norm_eps)
        self.fc_hidden = nn.Linear(width, width, bias=False)
        self.fc_embedding = nn.Linear(width, width, bias=False)
        self.layers = nn.ModuleList([DecoderBlock(config, kind) for kind in config.mtp.layer_types])
        self.hyper_connection_mixer = StreamMixer(config)

    def forward(self, previous_streams: Tensor, next_embeddings: Tensor, next_ids: Tensor, rotary: RotaryPair) -> Tensor:
        normalized = self.pre_fc_norm_hidden(previous_streams.flatten(-2)).reshape_as(previous_streams)
        token = self.fc_embedding(self.pre_fc_norm_embedding(next_embeddings))
        streams = self.fc_hidden(normalized) + token.unsqueeze(-2)
        for layer in self.layers:
            streams = layer(streams, next_ids, rotary)
        mixed, _ = self.hyper_connection_mixer(streams)
        return mixed


class Qwen4LanguageModel(nn.Module):
    def __init__(self, config: TextConfigType) -> None:
        super().__init__()
        self.config = config
        dtype = getattr(torch, config.dtype)
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size, config.pad_token_id, dtype=dtype)
        ple_indices = {layer: index for index, layer in enumerate(config.ple_layer_ids)}
        self.layers = nn.ModuleList([DecoderBlock(config, kind, ple_indices.get(layer)) for layer, kind in enumerate(config.layer_types, start=1)])
        self.hyper_connection_mixer = StreamMixer(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False, dtype=dtype)
        self.mtp = MultiTokenPredictor(config)
        self.to(dtype=dtype)
        for module in self.modules():
            if isinstance(module, (nn.Linear, nn.Conv1d, nn.Embedding)):
                nn.init.normal_(module.weight, std=config.initializer_range)
        # The lexical convolution starts at zero, so the initial PLE update is its gated value.
        for module in self.modules():
            if isinstance(module, PerLayerEmbedding):
                nn.init.zeros_(module.conv1d.weight)

    def forward(
        self,
        input_ids: Tensor,
        *,
        inputs_embeds: Tensor | None = None,
        position_ids: Tensor | None = None,
        predict_multiple_tokens: bool = False,
        initial_memory: DeltaMemory | None = None,
        return_memory: bool = False,
    ) -> DecoderOutputType:
        """
        Score the next token at each position in a batch of equal-length, unpadded sequences.

        Args:
            input_ids: Original token IDs with shape [batch, length], also used by the n-gram embedding.
            inputs_embeds: Optional decoder-width embeddings with image features already inserted.
            position_ids: Optional time, row, and column coordinates with shape [3, batch, length].
            predict_multiple_tokens: Also use token t+1 and decoder streams at t to score token t+2.
            initial_memory: Optional DeltaNet matrices in recurrent-layer order. Convolution, lexical and
                sparse attention history start fresh at this boundary.
            return_memory: Include the terminal float32 matrices without detaching their gradients.

        Returns:
            Main logits [batch, length, vocabulary], optional MTP logits [batch, length-1, vocabulary],
            and optional recurrent matrices [batch, value heads, key width, value width].
        """
        if input_ids.ndim != 2 or input_ids.dtype not in (torch.int32, torch.int64):
            raise ValueError("input_ids must be a two-dimensional integer tensor")
        batch, length = input_ids.shape
        if batch == 0 or not 1 <= length <= self.config.max_position_embeddings:
            raise ValueError(f"Expected a nonempty batch with 1 to {self.config.max_position_embeddings} tokens per sequence")
        input_ids = input_ids.long()
        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)
        elif inputs_embeds.shape != (batch, length, self.config.hidden_size):
            raise ValueError("inputs_embeds must have shape [batch, length, hidden_size]")
        elif torch.any((input_ids < 0) | (input_ids >= self.config.vocab_size)):
            raise ValueError("input_ids contain a token outside the configured vocabulary")
        if position_ids is None:
            position_ids = torch.arange(length, device=input_ids.device).expand(3, batch, length)
        elif position_ids.shape != (3, batch, length) or position_ids.dtype not in (torch.int32, torch.int64):
            raise ValueError("position_ids must have shape [3, batch, length] and integer coordinates")

        rotary = rotary_embeddings(self.config, position_ids, inputs_embeds.dtype)
        streams = inputs_embeds.unsqueeze(-2).expand(-1, -1, self.config.hc_count, -1)
        memories: list[Tensor] = []
        if initial_memory is not None and len(initial_memory) != self.config.layer_types.count("linear_attention"):
            raise ValueError("Expected one initial memory per DeltaNet layer")
        recurrent_index = 0
        for module in self.layers:
            layer = cast(DecoderBlock, module)
            if layer.linear_attn is not None and (return_memory or initial_memory is not None):
                state = initial_memory[recurrent_index] if initial_memory is not None else None
                streams, state = layer.forward_with_memory(streams, input_ids, rotary, state)
                if return_memory:
                    assert state is not None
                    memories.append(state)
                recurrent_index += 1
            else:
                streams = layer(streams, input_ids, rotary)
        mixed, _ = self.hyper_connection_mixer(streams)
        logits = self.lm_head(mixed)
        mtp_logits = None
        if predict_multiple_tokens:
            mtp_logits = logits[:, :0]
            if length > 1:
                next_rotary = (rotary[0][:, 1:], rotary[1][:, 1:])
                draft = self.mtp(streams[:, :-1], inputs_embeds[:, 1:], input_ids[:, 1:], next_rotary)
                mtp_logits = self.lm_head(draft)
        return DecoderOutputType(logits, mtp_logits, tuple(memories) if return_memory else None)
