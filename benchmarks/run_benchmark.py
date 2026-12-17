"""Benchmark custom decoders. Pass --draft to include both speculative cache modes."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from statistics import median

import torch

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from speculative_decoding.decoding.autoregressive import AutoregressiveDecoder, GenerationConfig
from speculative_decoding.decoding.sampling import SamplingConfig
from speculative_decoding.decoding.speculative import (
    SpeculativeGreedyConfig,
    SpeculativeGreedyDecoder,
    SpeculativeSamplingConfig,
    SpeculativeSamplingDecoder,
)
from speculative_decoding.models.adapter import HFModelAdapter


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", "--target", default="HuggingFaceTB/SmolLM-135M")
    parser.add_argument("--draft", help="Draft model ID or local checkpoint path")
    parser.add_argument("--draft-k", type=int, default=4)
    parser.add_argument("--mode", choices=["greedy", "sample"], default="greedy")
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--prompt", default="The future of artificial intelligence is")
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--warmups", type=int, default=1)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument(
        "--dtype", choices=["auto", "float16", "bfloat16", "float32"], default="auto",
    )
    parser.add_argument("--output", type=Path, default=None, help="Write results as JSON")

    args = parser.parse_args()
    if args.repeats < 1 or args.warmups < 0:
        parser.error("repeats must be >=1 and warmups must be >=0")
    if args.max_new_tokens < 1 or args.draft_k < 1:
        parser.error("max-new-tokens and draft-k must be >=1")

    adapter = HFModelAdapter.from_pretrained(args.model, device=args.device, dtype=args.dtype)
    prompt_ids = adapter.encode(args.prompt)
    eos_id = adapter.tokenizer.eos_token_id
    sampling = SamplingConfig(mode=args.mode)
    results = {
        "model": args.model,
        "draft_model": args.draft,
        "prompt": args.prompt,
        "prompt_tokens": prompt_ids.shape[1],
        "max_new_tokens": args.max_new_tokens,
        "draft_k": args.draft_k if args.draft else None,
        "mode": args.mode,
        "seed": args.seed,
        "device": str(adapter.device),
        "dtype": str(adapter.dtype),
        "gpu": (
            torch.cuda.get_device_name(adapter.device) if adapter.device.type == "cuda" else None
        ),
        "repeats": args.repeats,
        "warmups": args.warmups,
        "modes": {},
    }

    reference_tokens = None

    def measure(label, decoder, config, *, speculative=False):
        nonlocal reference_tokens
        kwargs = {"eos_token_id": eos_id}
        if args.mode == "sample":
            generator = torch.Generator(device=adapter.device)
            kwargs["generator"] = generator

        samples = []
        for repeat in range(args.warmups + args.repeats):
            if args.mode == "sample":
                generator.manual_seed(args.seed)
            result = decoder.generate(prompt_ids, config, **kwargs)
            if repeat >= args.warmups:
                samples.append(result)

        if args.mode == "greedy":
            if reference_tokens is None:
                reference_tokens = samples[0].new_token_ids
            if any(not torch.equal(reference_tokens, x.new_token_ids) for x in samples):
                raise AssertionError(f"Greedy output for {label} differs from the baseline")

        peak_bytes = [
            x.metrics.peak_gpu_memory_bytes for x in samples
            if x.metrics.peak_gpu_memory_bytes is not None
        ]
        record = {
            "median_latency_seconds": median(x.metrics.elapsed_seconds for x in samples),
            "median_tokens_per_second": median(x.metrics.tokens_per_second for x in samples),
            "generated_tokens": samples[0].metrics.generated_tokens,
            "forward_calls": median(x.metrics.forward_calls for x in samples),
            "target_forward_calls": median(
                x.target_forward_calls if speculative else x.metrics.forward_calls for x in samples
            ),
            "acceptance_rate": median(x.acceptance_rate for x in samples) if speculative else None,
            "peak_gpu_memory_bytes": max(peak_bytes, default=None),
        }
        results["modes"][label] = record
        acceptance = f"{record['acceptance_rate']:.1%}" if speculative else "n/a"
        peak = record["peak_gpu_memory_bytes"]
        memory = "n/a" if peak is None else f"{peak / 2**20:.1f} MiB"
        print(f"{label:>20}  {record['median_latency_seconds']:.3f} s | "
              f"{record['median_tokens_per_second']:.2f} tok/s | "
              f"target forwards {record['target_forward_calls']:g} | "
              f"acceptance {acceptance} | peak CUDA allocated {memory}")

    autoregressive = AutoregressiveDecoder(adapter.model)
    if args.draft:
        measure("autoregressive_cache", autoregressive, GenerationConfig(
            max_new_tokens=args.max_new_tokens, use_cache=True, sampling=sampling,
        ))
        # Load draft weights after measuring the target-only baseline's memory.
        draft = HFModelAdapter.from_pretrained(args.draft, device=args.device, dtype=args.dtype)
        if adapter.tokenizer.get_vocab() != draft.tokenizer.get_vocab():
            raise ValueError("Target/draft tokenizers have different token -> ID mappings")
        if eos_id != draft.tokenizer.eos_token_id:
            raise ValueError("Target/draft EOS token IDs differ")

        if args.mode == "greedy":
            decoder = SpeculativeGreedyDecoder(adapter.model, draft.model)
        else:
            decoder = SpeculativeSamplingDecoder(adapter.model, draft.model)
        uncached_label, cached_label = "speculative_no_cache", "speculative_cache"
        for label, use_cache in ((uncached_label, False), (cached_label, True)):
            config_args = dict(
                max_new_tokens=args.max_new_tokens, draft_k=args.draft_k, use_cache=use_cache,
            )
            if args.mode == "greedy":
                config = SpeculativeGreedyConfig(**config_args)
            else:
                config = SpeculativeSamplingConfig(**config_args, sampling=sampling)
            measure(label, decoder, config, speculative=True)
    else:
        uncached_label, cached_label = "no_cache", "with_cache"
        for label, use_cache in ((uncached_label, False), (cached_label, True)):
            measure(label, autoregressive, GenerationConfig(
                max_new_tokens=args.max_new_tokens, use_cache=use_cache, sampling=sampling,
            ))

    old = results["modes"][uncached_label]["median_latency_seconds"]
    new = results["modes"][cached_label]["median_latency_seconds"]
    results["cache_speedup"] = old / new if new else None
    print(f"Cache speedup: {results['cache_speedup']:.2f}x")

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"Saved: {args.output}")


if __name__ == "__main__":
    main()
