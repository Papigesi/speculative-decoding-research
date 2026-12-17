"""Track the tokens processed by a single model's KV cache."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor, nn


@dataclass
class CacheState:
    past_key_values: Any | None = None
    cached_length: int = 0

    def update(self, past_key_values: Any, *, processed_tokens: int) -> None:
        if processed_tokens < 1:
            raise ValueError("processed_tokens must be >= 1")
        if past_key_values is None:
            raise RuntimeError("Model returned no KV cache with use_cache=True")
        self.past_key_values = past_key_values
        self.cached_length += processed_tokens

    def pending_tokens(self, token_ids: Tensor) -> Tensor:
        """Return the suffix after the cache's prefix of this sequence."""
        if self.cached_length > token_ids.shape[1]:
            raise RuntimeError("KV cache extends beyond the supplied sequence")
        return token_ids[:, self.cached_length:]

    def forward(self, model: nn.Module, input_ids: Tensor) -> Tensor:
        """Process only the supplied suffix and return its next-token logits."""
        input_length = input_ids.shape[1]
        if input_length == 0:
            raise ValueError("A cached forward requires at least one pending token")
        total_length = self.cached_length + input_length
        outputs = model(
            input_ids=input_ids,
            attention_mask=torch.ones(
                (input_ids.shape[0], total_length), dtype=torch.long, device=input_ids.device,
            ),
            past_key_values=self.past_key_values,
            use_cache=True,
            return_dict=True,
        )
        cache = outputs.past_key_values
        if not callable(getattr(cache, "crop", None)) or not callable(
            getattr(cache, "get_seq_length", None)
        ):
            raise RuntimeError(
                "Cached speculation requires a croppable KV cache such as DynamicCache"
            )
        if any(getattr(cache, "is_sliding", ())):
            raise RuntimeError("Cached speculation requires full-context KV cache layers")
        if cache.get_seq_length() != total_length:
            raise RuntimeError("Model KV cache length does not match the processed tokens")
        if outputs.logits.shape[1] != input_length:
            raise RuntimeError("Model must return logits for all supplied tokens")
        self.update(cache, processed_tokens=input_length)
        return outputs.logits

    def crop(self, committed_prefix_length: int) -> None:
        """Discard rejected positions in place, without extending a shorter cache."""
        if committed_prefix_length < 0:
            raise ValueError("Committed prefix length must be nonnegative")
        if self.cached_length > committed_prefix_length:
            self.past_key_values.crop(committed_prefix_length)
            if self.past_key_values.get_seq_length() != committed_prefix_length:
                raise RuntimeError("Model KV cache did not crop to the committed prefix")
            self.cached_length = committed_prefix_length
