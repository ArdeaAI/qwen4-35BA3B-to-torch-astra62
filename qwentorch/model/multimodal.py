from collections import deque
from collections.abc import Sequence
from itertools import groupby

import torch
from torch import Tensor, nn

from qwentorch.model.config import Qwen4ConfigType
from qwentorch.model.decoder import DecoderOutputType, Qwen4LanguageModel
from qwentorch.model.vision import VisionEncoder


class Qwen4ForConditionalGeneration(nn.Module):
    def __init__(self, config: Qwen4ConfigType) -> None:
        super().__init__()
        if config.vision_config.out_hidden_size != config.text_config.hidden_size:
            raise ValueError("The vision merger output width must match the language decoder width")
        self.config = config
        self.language_model = Qwen4LanguageModel(config.text_config)
        self.visual = VisionEncoder(config.vision_config, dtype=self.language_model.embed_tokens.weight.dtype)

    def _merge_row(self, token_types: list[int], embeddings: Tensor, media: Sequence[Tensor]) -> tuple[Tensor, Tensor]:
        items = iter(media)
        groups: deque[Tensor] = deque()
        features: list[Tensor] = []
        coordinates: list[Tensor] = []
        offset = 0
        position = 0
        for token_type, run in groupby(token_types):
            count = sum(1 for _ in run)
            if token_type == 0:
                features.append(embeddings[offset : offset + count])
                coordinates.append(torch.arange(count, device=embeddings.device).expand(3, -1) + position)
                position += count
            else:
                if not groups:
                    pixels = next(items, None)
                    if pixels is None:
                        raise ValueError("A visual placeholder span is missing its image or video group")
                    modality = self.config.image_token_id if pixels.ndim == 3 else self.config.video_token_id
                    if modality != token_type:
                        raise ValueError("The visual input modality does not match its placeholder span")
                    groups.extend(self.visual(pixels).unbind(0))
                elif token_type != self.config.video_token_id:
                    raise ValueError("Expected a video placeholder span for the remaining clip frames")
                group = groups.popleft()
                height, width, _ = group.shape
                if count != height * width:
                    raise ValueError(f"Visual grid requires {height * width} placeholder tokens, found {count}")
                features.append(group.flatten(0, 1))
                rows, cols = torch.meshgrid(torch.arange(height, device=embeddings.device), torch.arange(width, device=embeddings.device), indexing="ij")
                # Qwen separates temporal groups with text. Each visual span starts its time axis at zero.
                coordinates.append(torch.stack((torch.zeros_like(rows), rows, cols)).flatten(1) + position)
                position += max(height, width)
            offset += count
        if groups or next(items, None) is not None:
            raise ValueError("The prompt has unused visual inputs or video groups")
        return torch.cat(features), torch.cat(coordinates, dim=1)

    def forward(self, input_ids: Tensor, *, media: Sequence[Sequence[Tensor]] | None = None, predict_multiple_tokens: bool = False) -> DecoderOutputType:
        """
        Score an unpadded batch, replacing each visual placeholder span with its features.

        Args:
            input_ids: Integer token IDs [batch, length], including the original visual IDs.
            media: One sequence per batch row, in prompt order. Each RGB image supplies one
                image span. A clip supplies one video span for each temporal patch group.
            predict_multiple_tokens: Also return teacher-forced multi-token predictions.

        Returns:
            The language decoder's next-token and optional multi-token logits.
        """
        visual = (input_ids == self.config.image_token_id) | (input_ids == self.config.video_token_id)
        if media is None:
            if visual.any():
                raise ValueError("A visual placeholder span is missing its image or video group")
            return self.language_model(input_ids, predict_multiple_tokens=predict_multiple_tokens)
        if input_ids.ndim != 2 or input_ids.dtype not in (torch.int32, torch.int64) or input_ids.numel() == 0:
            raise ValueError("Expected a nonempty two-dimensional integer tensor of input IDs")
        if len(media) != input_ids.size(0):
            raise ValueError("Provide one sequence of visual inputs per batch row")
        if input_ids.size(1) > self.config.text_config.max_position_embeddings:
            raise ValueError("Prompt exceeds the decoder context length")
        embeddings = self.language_model.embed_tokens(input_ids)
        token_types = torch.where(visual, input_ids, 0).tolist()
        rows = []
        positions = []
        for types, row, items in zip(token_types, embeddings, media, strict=True):
            merged, coordinates = self._merge_row(types, row, items)
            rows.append(merged)
            positions.append(coordinates)
        return self.language_model(
            input_ids,
            inputs_embeds=torch.stack(rows),
            position_ids=torch.stack(positions, dim=1),
            predict_multiple_tokens=predict_multiple_tokens,
        )
