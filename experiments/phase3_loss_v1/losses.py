"""The five losses. O is the old masked log-loss, A is expected absolute regret and R expected relative regret."""
from __future__ import annotations

import numpy as np

from .protocol import FAMILIES, COMBINED, require


def regrets(costs):
    """Integer regrets first, then float64. Also returns the relative regrets."""
    costs = np.asarray(costs)
    require(costs.ndim == 1 and len(costs) and np.issubdtype(costs.dtype, np.integer) and costs.min() >= 1,
            "Teacher costs must be integers of at least 1")
    low = int(costs.min())
    absolute = (costs.astype(np.int64) - low).astype(np.float64)
    return absolute, absolute / float(low)


def tensors(rows, scaler, size):
    """Padded arrays in the layout of the old trainer, with the two regret tables added."""
    import torch
    x = np.zeros((len(rows), size, scaler.n_features_in_), dtype=np.float64)
    valid = np.zeros((len(rows), size), dtype=bool)
    best = valid.copy()
    absolute, relative = np.zeros((2, len(rows), size), dtype=np.float64)
    scaled = scaler.transform(np.concatenate([s.x for s in rows]))
    offset = 0
    for i, s in enumerate(rows):
        n = len(s.q)
        x[i, :n] = scaled[offset:offset + n]
        valid[i, :n] = True
        best[i, :n] = s.q == s.q.min()
        absolute[i, :n], relative[i, :n] = regrets(s.q)
        offset += n
    return tuple(torch.from_numpy(a) for a in (x, valid, best, absolute, relative))


def log_loss(score, valid, best):
    return (score.masked_fill(~valid, -float("inf")).logsumexp(1) - score.masked_fill(~best, -float("inf")).logsumexp(1))


def expected(score, valid, table):
    """Padding has probability zero and table value zero, so it adds nothing and gets no gradient."""
    return (score.masked_fill(~valid, -float("inf")).softmax(1) * table).sum(1)


def components(score, valid, best, absolute, relative):
    return log_loss(score, valid, best), expected(score, valid, absolute), expected(score, valid, relative)


def per_state(family, coefficient, score, valid, best, absolute, relative):
    require(family in FAMILIES, f"Unknown loss: {family}")
    require((coefficient is not None) == (family in COMBINED), "Only M3 and M4 take a coefficient")
    if family == "m1":
        return expected(score, valid, absolute)
    if family == "m2":
        return expected(score, valid, relative)
    value = log_loss(score, valid, best)
    if family == "m0":
        return value
    require(type(coefficient) is float and 0 < coefficient < float("inf"), "Invalid coefficient")
    return value + coefficient * expected(score, valid, absolute if family == "m3" else relative)
