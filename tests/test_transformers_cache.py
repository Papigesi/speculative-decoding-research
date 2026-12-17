import torch
from transformers import LlamaConfig, LlamaForCausalLM
from transformers.cache_utils import DynamicCache

from speculative_decoding.cache.manager import CacheState
from speculative_decoding.decoding.sampling import SamplingConfig
from speculative_decoding.speculative.draft import DraftGenerator
from speculative_decoding.speculative.verifier import TargetVerifier


@torch.inference_mode()
def test_llama_dynamic_cache_logits_and_draft_probs_match_after_crop():
    """Exercise the Transformers cache API without weights or network access."""
    config = LlamaConfig(
        vocab_size=19, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
        num_attention_heads=2, num_key_value_heads=1,
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(781)
        model = LlamaForCausalLM(config).eval()
    verifier = TargetVerifier(model)
    target_cache = CacheState()
    draft = DraftGenerator(model)
    draft_cache = CacheState()
    sampling = SamplingConfig(mode="sample", temperature=0.8, top_k=8, top_p=0.9)
    prompt = torch.tensor([[3, 1, 4]])
    prefix = prompt

    for seed in (15, 81):
        expected_draft = draft.propose_sampling(
            prefix, num_tokens=3, sampling=sampling, generator=torch.Generator().manual_seed(seed),
        )
        actual_draft = draft.propose_sampling(
            prefix, num_tokens=3, sampling=sampling, generator=torch.Generator().manual_seed(seed),
            cache=draft_cache,
        )
        torch.testing.assert_close(actual_draft.token_ids, expected_draft.token_ids)
        torch.testing.assert_close(actual_draft.draft_probs, expected_draft.draft_probs,
                                   rtol=1e-5, atol=1e-6)
        expected = verifier._aligned_logits(prefix, actual_draft.token_ids)
        actual = verifier._aligned_logits(prefix, actual_draft.token_ids, target_cache)
        assert actual.shape == (1, 4, config.vocab_size)
        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
        assert isinstance(target_cache.past_key_values, DynamicCache)
        assert isinstance(draft_cache.past_key_values, DynamicCache)
        assert target_cache.cached_length == prefix.shape[1] + 3
        assert draft_cache.cached_length == prefix.shape[1] + 2
        assert target_cache.past_key_values is not draft_cache.past_key_values

        # Force a partial rejection and leave a different correction pending for both caches.
        keep = prefix.shape[1] + 1
        correction = (actual_draft.token_ids[:, 1:2] + 1) % config.vocab_size
        for state in (target_cache, draft_cache):
            original_cache = state.past_key_values
            state.crop(keep)
            assert state.past_key_values is original_cache
            assert state.cached_length == state.past_key_values.get_seq_length() == keep
        prefix = torch.cat((prefix, actual_draft.token_ids[:, :1], correction), dim=1)
        for state in (target_cache, draft_cache):
            torch.testing.assert_close(state.pending_tokens(prefix), correction)
