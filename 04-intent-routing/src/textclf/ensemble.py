"""Blend the saved per-model test probabilities and apply the pre-registered pass rule.

The ensemble is not a model: it is a deterministic function of predictions the run already saved, so it can be
evaluated without retraining and re-checked from the same ``preds/*.npy`` files at any time. Two things live here
so that they can be tested rather than asserted in prose: the blend itself, and the three-condition rule written
into ``configs/banking77.yaml`` before the blend's numbers were computed.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np


def blend(probs: Sequence[np.ndarray], weights: Sequence[float] | None = None) -> np.ndarray:
    """Weighted average of probability matrices, renormalised to sum to 1 per row.

    Args:
        probs: two or more ``(n_examples, n_classes)`` arrays that describe the same examples in the same order.
        weights: one non-negative weight per array; equal weights when omitted. They are normalised, so
            ``weights=[1, 1]``, ``[0.5, 0.5]`` and ``[2, 2]`` give the same result.

    Returns:
        A ``(n_examples, n_classes)`` float64 array.

    Raises:
        ValueError: if the shapes disagree, or a weight is negative or all weights are 0.
    """
    if len(probs) == 0:
        raise ValueError("blend needs at least one probability matrix")
    shape = np.shape(probs[0])
    if any(np.shape(p) != shape for p in probs):
        raise ValueError(f"all matrices must share one shape, got {[np.shape(p) for p in probs]}")
    w = np.ones(len(probs), dtype=np.float64) if weights is None else np.asarray(weights, dtype=np.float64)
    if len(w) != len(probs):
        raise ValueError(f"{len(w)} weights for {len(probs)} matrices")
    if (w < 0).any() or w.sum() <= 0:
        raise ValueError(f"weights must be non-negative and not all 0, got {w.tolist()}")
    w = w / w.sum()
    out = np.zeros(shape, dtype=np.float64)
    for weight, p in zip(w, probs, strict=True):
        out += weight * np.asarray(p, dtype=np.float64)
    # a weighted average of rows that each sum to 1 can drift by an ulp; renormalise so ECE sees probabilities
    return out / out.sum(axis=1, keepdims=True)


def pass_rule(mean_candidate: float, mean_incumbent: float, seed_diffs: Sequence[float],
              bootstrap: dict[str, float], min_seed_wins: int = 2) -> dict[str, object]:
    """The rule from ``configs/banking77.yaml``: three conditions, all of which must hold.

    Args:
        mean_candidate: mean test macro-F1 of the candidate over the seeds.
        mean_incumbent: mean test macro-F1 of the model it would replace.
        seed_diffs: per-seed ``candidate - incumbent`` macro-F1 differences.
        bootstrap: the seed-0 paired bootstrap of the same difference (``ci_low``/``ci_high``).
        min_seed_wins: how many seeds the candidate must win on (strictly greater).

    Returns:
        ``{"adopt": bool, "conditions": {name: bool}, "seed_wins": int}``.
    """
    wins = sum(1 for d in seed_diffs if d > 0)
    conditions = {
        "mean_higher": bool(mean_candidate > mean_incumbent),
        "ci_excludes_zero": bool(bootstrap["ci_low"] > 0),
        "majority_of_seeds": bool(wins >= min_seed_wins),
    }
    return {"adopt": all(conditions.values()), "conditions": conditions, "seed_wins": wins}
