"""Compatibility helpers for running the PassLLM search code on Transformers 5.x."""

from __future__ import annotations

from pathlib import Path
import sys

import torch
from transformers import DynamicCache


def install(upstream: Path):
    sys.path.insert(0, str(upstream))
    import src.search.search as search

    search._reorder_cache = reorder_cache
    search._merge_cache = merge_cache
    search._cache_slice = cache_slice
    search._cache_concat = cache_concat
    original_remap_logits = search.remap_logits

    def remap_logits_float32(vocab, logits):
        return original_remap_logits(vocab, logits).float()

    search.remap_logits = remap_logits_float32
    original_predict_next = search.predict_next

    def predict_next_without_mutating_cache(
        model, vocab, input_ids, past_key_values=None
    ):
        if isinstance(past_key_values, DynamicCache):
            past_key_values = clone_cache(past_key_values)
        return original_predict_next(
            model, vocab, input_ids, past_key_values=past_key_values
        )

    search.predict_next = predict_next_without_mutating_cache
    return search


def clone_cache(cache: DynamicCache) -> DynamicCache:
    cloned = DynamicCache()
    for index, layer in enumerate(cache.layers):
        cloned.update(layer.keys, layer.values, index)
    return cloned


def reorder_cache(cache: DynamicCache, beam_idx: torch.Tensor) -> DynamicCache:
    result = clone_cache(cache)
    result.batch_select_indices(beam_idx)
    return result


def merge_cache(left: DynamicCache | None, right: DynamicCache) -> DynamicCache:
    if left is None:
        return clone_cache(right)
    result = DynamicCache()
    for index, (a, b) in enumerate(zip(left.layers, right.layers)):
        result.update(
            torch.cat([a.keys, b.keys], dim=0),
            torch.cat([a.values, b.values], dim=0),
            index,
        )
    return result


def cache_slice(cache: DynamicCache, token_indices: torch.Tensor) -> DynamicCache:
    result = DynamicCache()
    for index, layer in enumerate(cache.layers):
        result.update(
            layer.keys[:, :, token_indices, :],
            layer.values[:, :, token_indices, :],
            index,
        )
    return result


def cache_concat(left: DynamicCache, right: DynamicCache | None) -> DynamicCache:
    if right is None:
        return left
    result = DynamicCache()
    for index, (a, b) in enumerate(zip(left.layers, right.layers)):
        result.update(
            torch.cat([a.keys, b.keys], dim=-2),
            torch.cat([a.values, b.values], dim=-2),
            index,
        )
    return result
