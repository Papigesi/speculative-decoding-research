from dataclasses import dataclass, field
from itertools import product
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from speculative_decoding.decoding.autoregressive import AutoregressiveDecoder, GenerationConfig
from speculative_decoding.decoding.sampling import SamplingConfig
from speculative_decoding.decoding.speculative import (
    SpeculativeGreedyConfig,
    SpeculativeGreedyDecoder,
    SpeculativeSamplingConfig,
    SpeculativeSamplingDecoder,
)


@dataclass
class TokenCache:
    tokens: torch.Tensor
    crops: list[int] = field(default_factory=list)

    def get_seq_length(self) -> int:
        return self.tokens.shape[1]

    def crop(self, length: int) -> None:
        self.crops.append(length)
        self.tokens = self.tokens[:, :length]


class ContextLM(nn.Module):
    """Toy causal LM whose predictions depend on the entire prefix and its positions."""

    def __init__(self, *, mismatch_position=None, binary=False, is_draft=False, trace=True):
        super().__init__()
        self.dummy = nn.Parameter(torch.zeros(()))
        self.mismatch_position = mismatch_position
        self.binary = binary
        self.is_draft = is_draft
        self.trace = trace
        self.calls: list[tuple[list[int], list[int]]] = []
        self.caches: list[TokenCache] = []

    def forward(self, *, input_ids, attention_mask, use_cache, return_dict, past_key_values=None):
        assert return_dict
        prior = input_ids[:, :0] if past_key_values is None else past_key_values.tokens
        if self.trace:
            self.calls.append((prior[0].tolist(), input_ids[0].tolist()))
        full = torch.cat((prior, input_ids), dim=1)
        assert attention_mask.shape == full.shape
        assert torch.all(attention_mask == 1)
        positions = torch.arange(prior.shape[1], full.shape[1])
        prefix_sums = full.cumsum(dim=1)[:, prior.shape[1]:]

        if self.binary:
            even = (prefix_sums + positions) % 2 == 0
            even_prob, odd_prob = (0.68, 0.88) if self.is_draft else (0.22, 0.73)
            p_one = torch.where(even, even_prob, odd_prob)
            logits = torch.stack((1 - p_one, p_one), dim=-1).log()
        else:
            preferred = (prefix_sums + 2 * positions + 1) % 17
            if self.mismatch_position is not None:
                preferred = (preferred + (positions == self.mismatch_position)) % 17
            logits = torch.full((*input_ids.shape, 17), -10.0)
            logits.scatter_(2, preferred.unsqueeze(-1), 10.0)

        cache = past_key_values
        if use_cache:
            if cache is None:
                cache = TokenCache(full)
                if self.trace:
                    self.caches.append(cache)
            else:
                cache.tokens = full
        return SimpleNamespace(logits=logits, past_key_values=cache)


def deterministic_decoder(target, draft, *, sample, use_cache, max_new_tokens, draft_k):
    options = dict(max_new_tokens=max_new_tokens, draft_k=draft_k, use_cache=use_cache)
    if sample:
        return SpeculativeSamplingDecoder(target, draft), SpeculativeSamplingConfig(
            **options, sampling=SamplingConfig(mode="sample", top_k=1),
        )
    return SpeculativeGreedyDecoder(target, draft), SpeculativeGreedyConfig(**options)


@pytest.mark.parametrize("sample", [False, True], ids=["greedy", "sample"])
@pytest.mark.parametrize("mismatch", [0, 1, 2, None], ids=["first", "middle", "last", "accept-all"])
def test_rollback_and_pending_tokens_match_full_prefix(sample, mismatch):
    prompt = torch.tensor([[4, 2]])
    target = ContextLM()
    draft = ContextLM(mismatch_position=None if mismatch is None else 1 + mismatch)
    decoder, config = deterministic_decoder(
        target, draft, sample=sample, use_cache=True, max_new_tokens=9, draft_k=3,
    )
    cached = decoder.generate(prompt, config)
    target_full = ContextLM()
    draft_full = ContextLM(mismatch_position=draft.mismatch_position)
    uncached_decoder, uncached_config = deterministic_decoder(
        target_full, draft_full, sample=sample, use_cache=False, max_new_tokens=9, draft_k=3,
    )
    uncached = uncached_decoder.generate(prompt, uncached_config)
    expected = AutoregressiveDecoder(ContextLM()).generate(
        prompt, GenerationConfig(max_new_tokens=9),
    )
    torch.testing.assert_close(cached.sequences, uncached.sequences)
    torch.testing.assert_close(cached.sequences, expected.sequences)
    assert not target_full.caches and not draft_full.caches
    assert cached.target_forward_calls == len(target.calls) == cached.rounds
    assert cached.draft_forward_calls == len(draft.calls)
    assert cached.metrics.forward_calls == len(target.calls) + len(draft.calls)
    assert target.calls[0][0] == draft.calls[0][0] == []
    assert len(target.calls[0][1]) == 5
    assert [len(tokens) for _, tokens in draft.calls[:3]] == [2, 1, 1]

    sequence = expected.sequences[0].tolist()
    target_prefix, target_input = target.calls[1]
    draft_prefix, draft_input = draft.calls[3]
    if mismatch is None:
        assert not target.caches[0].crops and not draft.caches[0].crops
        assert target_prefix == sequence[:5]
        assert target_input[0] == sequence[5]
        assert draft_prefix == sequence[:4]
        assert draft_input == sequence[4:6]  # last proposal and bonus
        assert cached.bonus_tokens == 2
    else:
        keep = 2 + mismatch
        assert target.caches[0].crops == [keep]
        assert draft.caches[0].crops == ([keep] if mismatch < 2 else [])
        assert target_prefix == draft_prefix == sequence[:keep]
        assert target_input[0] == sequence[keep]
        assert draft_input == sequence[keep:keep + 1]  # correction
        assert cached.rejection_rounds == 1

    for model in (target, draft):
        assert len(model.caches) == 1
        length = model.caches[0].get_seq_length()
        torch.testing.assert_close(model.caches[0].tokens, expected.sequences[:, :length])
    assert target.caches[0] is not draft.caches[0]


@pytest.mark.parametrize("sample", [False, True], ids=["greedy", "sample"])
@pytest.mark.parametrize(
    "budget,eos_index,mismatch,expected_count,expected_accepted,expected_bonus",
    [
        (8, 0, 2, 1, 1, 0),  # accepted EOS before a later mismatch
        (8, 0, 0, 1, 0, 0),  # correction is EOS
        (8, 3, None, 4, 3, 1),  # bonus is EOS
        (3, None, None, 3, 3, 0),  # accepts the last token of the budget
        (1, None, 0, 1, 0, 0),  # correction uses the last token of the budget
    ],
)
def test_terminal_round(
    sample, budget, eos_index, mismatch, expected_count, expected_accepted, expected_bonus,
):
    prompt = torch.tensor([[4, 2]], dtype=torch.int32)
    autoregressive = AutoregressiveDecoder(ContextLM())
    expected = autoregressive.generate(
        prompt, GenerationConfig(max_new_tokens=budget),
    ).new_token_ids
    eos = None if eos_index is None else [int(expected[0, eos_index]), 99]
    for use_cache in (False, True):
        target = ContextLM()
        draft = ContextLM(mismatch_position=None if mismatch is None else 1 + mismatch)
        decoder, config = deterministic_decoder(
            target, draft, sample=sample, use_cache=use_cache, max_new_tokens=budget, draft_k=3,
        )
        result = decoder.generate(prompt, config, eos_token_id=eos)
        torch.testing.assert_close(result.new_token_ids, expected[:, :expected_count])
        assert result.stop_reason == ("eos" if eos is not None else "length")
        assert result.target_forward_calls == 1
        assert result.draft_forward_calls == min(budget, 3)
        assert result.accepted_draft_tokens == expected_accepted
        assert result.bonus_tokens == expected_bonus
        assert result.rejection_rounds == int(mismatch == 0)
        if use_cache:
            keep = prompt.shape[1] + expected_accepted
            for model in (target, draft):
                length = model.caches[0].get_seq_length()
                assert length <= keep
                torch.testing.assert_close(
                    model.caches[0].tokens, result.sequences[:, :length], check_dtype=False,
                )


@pytest.mark.parametrize("sample", [False, True], ids=["greedy", "sample"])
def test_cache_isolation_between_generations(sample):
    target, draft = ContextLM(), ContextLM(mismatch_position=2)
    decoder, config = deterministic_decoder(
        target, draft, sample=sample, use_cache=True, max_new_tokens=7, draft_k=3,
    )
    first_prompt = torch.tensor([[4, 2, 6]])
    second_prompt = torch.tensor([[1]])
    first = decoder.generate(first_prompt, config)
    second = decoder.generate(second_prompt, config)
    repeated = decoder.generate(first_prompt, config)
    reference = AutoregressiveDecoder(ContextLM()).generate(
        second_prompt, GenerationConfig(max_new_tokens=7),
    )
    torch.testing.assert_close(second.sequences, reference.sequences)
    torch.testing.assert_close(first.sequences, repeated.sequences)
    assert len({id(cache) for model in (target, draft) for cache in model.caches}) == 6
    fresh_calls = [call for call in draft.calls if not call[0]]
    assert fresh_calls == [([], [4, 2, 6]), ([], [1]), ([], [4, 2, 6])]


@pytest.mark.parametrize("use_cache", [False, True], ids=["uncached", "cached"])
def test_exact_sampling_joint_distribution(use_cache):
    # The joint law exercises bonus logits, residual sampling, and conditioning after rollback.
    decoder = SpeculativeSamplingDecoder(
        ContextLM(binary=True, trace=False), ContextLM(binary=True, is_draft=True, trace=False),
    )
    config = SpeculativeSamplingConfig(max_new_tokens=3, draft_k=2, use_cache=use_cache)
    prompt = torch.tensor([[0, 1]])
    rng = torch.Generator().manual_seed(421)
    outcomes = dict.fromkeys(product((0, 1), repeat=3), 0)
    trials = 2400
    rejected = bonuses = 0
    for _ in range(trials):
        result = decoder.generate(prompt, config, generator=rng)
        outcomes[tuple(result.new_token_ids[0].tolist())] += 1
        rejected += result.rejection_rounds
        bonuses += result.bonus_tokens
    assert rejected > 0 and bonuses > 0
    for tokens, count in outcomes.items():
        total, probability = 1, 1.0
        for position, token in enumerate(tokens, start=1):
            p_one = 0.22 if (total + position) % 2 == 0 else 0.73
            probability *= p_one if token else 1 - p_one
            total += token
        assert count / trials == pytest.approx(probability, abs=0.035), tokens
