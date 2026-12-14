"""Maximal Marginal Relevance: pick candidates that are relevant AND not redundant."""
import numpy as np


def _normalize(x):
    x = np.asarray(x, dtype=np.float32)
    norms = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.maximum(norms, 1e-12)


def mmr_select(query, candidates, k: int, lambda_mult: float = 0.7) -> list[int]:
    """Return indices of up to k candidates.

    lambda_mult=1.0 is pure relevance; lower values push for diversity.
    """
    if len(candidates) == 0 or k <= 0:
        return []
    q = _normalize(query)
    c = _normalize(candidates)
    relevance = c @ q
    selected: list[int] = []
    remaining = set(range(len(c)))
    while remaining and len(selected) < k:
        if not selected:
            best = max(remaining, key=lambda i: relevance[i])
        else:
            chosen = c[selected]

            def score(i):
                redundancy = float(np.max(chosen @ c[i]))
                return lambda_mult * float(relevance[i]) - (1 - lambda_mult) * redundancy

            best = max(remaining, key=score)
        selected.append(best)
        remaining.remove(best)
    return selected
