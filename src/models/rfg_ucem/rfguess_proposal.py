"""Correct proposal densities for the frozen RFGuess ancestor sampler.

The branch sampler returns candidates in termination order but its ``logps``
array in original sample-index order, and it omits the END transition.  The
adapter does not alter sampling or model prediction: it rescores the returned
candidates using the existing batched model API.  At the forced maximum
length, the proposal probability is the prefix probability without END.
"""
from __future__ import annotations

import numpy as np


def score_sampled_candidates(module, classifier, candidates: list[str], *,
                             max_len: int = 32, chunk_size: int = 2048,
                             delta: float = 1e-3) -> np.ndarray:
    if chunk_size < 1 or max_len < 1:
        raise ValueError("chunk_size and max_len must be positive")
    if any(len(candidate) > max_len for candidate in candidates):
        raise ValueError("sample exceeds max_len")
    logps = np.empty(len(candidates), dtype=np.float64)
    for start in range(0, len(candidates), chunk_size):
        block = candidates[start:start + chunk_size]
        scored = np.asarray(module.batch_password_logprobs(
            classifier, block, delta=delta), dtype=np.float64)
        forced = [i for i, candidate in enumerate(block) if len(candidate) == max_len]
        if forced:
            features = np.asarray([
                module.prefix_features(block[i], max_len) for i in forced
            ], dtype=np.int8)
            probs = module.smooth_proba(classifier, features, delta)
            # ``batch_password_logprobs`` scores an END event at max_len,
            # whereas sample_batch forcibly returns an unfinished prefix.
            scored[forced] -= np.log(probs[:, module.END_LABEL])
        logps[start:start + len(block)] = scored
    return logps


def sample_with_aligned_logprobs(module, classifier, n: int, *, seed: int,
                                max_len: int = 32, chunk_size: int = 2048,
                                delta: float = 1e-3):
    candidates, branch_logps = module.sample_batch(
        classifier, n, rng_seed=seed, max_len=max_len, delta=delta)
    if len(candidates) != n or len(branch_logps) != n:
        raise ValueError("RFGuess sampler did not return the requested sample count")
    aligned = score_sampled_candidates(module, classifier, candidates,
        max_len=max_len, chunk_size=chunk_size, delta=delta)
    if not np.all(np.isfinite(aligned)):
        raise ValueError("non-finite RFGuess proposal density")
    return candidates, aligned


class RFGuessProposalModule:
    """API-compatible scoring facade for the frozen branch implementation."""

    def __init__(self, module, *, max_len: int = 32, chunk_size: int = 2048):
        self.module = module
        self.max_len = max_len
        self.chunk_size = chunk_size

    def sample_batch(self, classifier, n: int, *, rng_seed: int, delta: float = 1e-3):
        return sample_with_aligned_logprobs(self.module, classifier, n,
            seed=rng_seed, max_len=self.max_len, chunk_size=self.chunk_size,
            delta=delta)

    def batch_password_logprobs(self, classifier, candidates, delta: float = 1e-3):
        return score_sampled_candidates(self.module, classifier, list(candidates),
            max_len=self.max_len, chunk_size=self.chunk_size, delta=delta)

    def password_logprob(self, classifier, candidate, delta: float = 1e-3):
        return float(self.batch_password_logprobs(classifier, [candidate], delta=delta)[0])

    def __getattr__(self, name):
        return getattr(self.module, name)
