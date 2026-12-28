"""Estimation over independent runs, after reducing all repeated measurements."""

from __future__ import annotations

import torch


def paired_estimate(differences, *, seed, repeats=32768):
    """Mean difference and a percentile bootstrap over matched *units*.

    Supply one difference per independent training run or population. Shared
    trials within that unit must be aggregated before calling this function.
    """
    d = torch.as_tensor(differences, dtype=torch.float64, device="cpu")
    if d.ndim != 1 or d.numel() == 0 or not d.isfinite().all() or repeats < 1:
        raise ValueError("Expected finite, nonempty paired contrasts")
    g = torch.Generator().manual_seed(seed)
    batches = []
    for start in range(0, repeats, 1024):
        indices = torch.randint(
            len(d), (min(1024, repeats - start), len(d)), generator=g
        )
        batches.append(d[indices].mean(dim=1))
    bounds = torch.quantile(torch.cat(batches), d.new_tensor([0.025, 0.975]))
    return {
        "differences": d.tolist(),
        "mean": float(d.mean()),
        "positive": int((d > 0).sum()),
        "zero": int((d == 0).sum()),
        "bootstrap_seed": seed,
        "repeats": repeats,
        "percentiles": bounds.tolist(),
    }
