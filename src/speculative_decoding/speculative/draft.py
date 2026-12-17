from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn

from speculative_decoding.cache.manager import CacheState
from speculative_decoding.decoding.sampling import SamplingConfig, logits_to_probs


@dataclass(frozen=True)
class DraftProposal:
    token_ids: Tensor  # [1, k]
    forward_calls: int


@dataclass(frozen=True)
class SamplingDraftProposal:
    token_ids: Tensor  # [1, k]
    draft_probs: Tensor  # [1, k, vocab] full q_i needed on rejection
    forward_calls: int


class DraftGenerator:
    def __init__(self, model: nn.Module) -> None:
        self.model = model
        self.model.eval()

    @staticmethod
    def _validate(prefix_ids: Tensor, num_tokens: int) -> None:
        if prefix_ids.ndim != 2 or prefix_ids.shape[0] != 1 or prefix_ids.shape[1] < 1:
            raise ValueError("prefix_ids must have shape [1, nonempty_length]")
        if prefix_ids.dtype not in (torch.int32, torch.int64):
            raise TypeError("prefix_ids must contain integer token IDs")
        if num_tokens < 1:
            raise ValueError("num_tokens field must be greater than 0")

    def _next_logits(self, context: Tensor, cache: CacheState | None) -> Tensor:
        if cache is not None:
            return cache.forward(self.model, context)[:, -1, :]
        outputs = self.model(
            input_ids=context,
            attention_mask=torch.ones_like(context, dtype=torch.long),
            use_cache=False,
            return_dict=True,
        )
        return outputs.logits[:, -1, :]

    @torch.inference_mode()
    def propose(
        self, prefix_ids: Tensor, *, num_tokens: int, cache: CacheState | None = None,
    ) -> DraftProposal:
        self._validate(prefix_ids, num_tokens)
        context = prefix_ids if cache is None else cache.pending_tokens(prefix_ids)
        proposed: list[Tensor] = []

        for _ in range(num_tokens):
            token = self._next_logits(context, cache).argmax(dim=-1, keepdim=True)
            proposed.append(token)
            context = torch.cat((context, token), dim=1) if cache is None else token

        return DraftProposal(token_ids=torch.cat(proposed, dim=1), forward_calls=num_tokens)

    @torch.inference_mode()
    def propose_sampling(
        self,
        prefix_ids: Tensor,
        *,
        num_tokens: int,
        sampling: SamplingConfig,
        generator: torch.Generator | None = None,
        cache: CacheState | None = None,
    ) -> SamplingDraftProposal:
        self._validate(prefix_ids, num_tokens)
        if sampling.mode != "sample":
            raise ValueError("propose_sampling requires SamplingConfig(mode='sample')")

        context = prefix_ids if cache is None else cache.pending_tokens(prefix_ids)
        tokens: list[Tensor] = []
        distributions: list[Tensor] = []

        for _ in range(num_tokens):
            probs = logits_to_probs(self._next_logits(context, cache), sampling)
            token = torch.multinomial(probs, num_samples=1, generator=generator)
            distributions.append(probs)
            tokens.append(token)
            context = torch.cat((context, token), dim=1) if cache is None else token

        return SamplingDraftProposal(
            token_ids=torch.cat(tokens, dim=1),
            draft_probs=torch.stack(distributions, dim=1),
            forward_calls=num_tokens,
        )
