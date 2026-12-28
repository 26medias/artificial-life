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


def paired_curves(differences, *, seed, repeats=8192):
    """Pointwise intervals with the same whole-unit resample across outcomes.

    Each entry is a matrix [independent unit, measurement]. A reuse-count
    matrix avoids materializing [repeats, units, measurements]. Original
    observations should be archived separately. These are marginal intervals.
    """
    data = {
        k: torch.as_tensor(x, device="cpu", dtype=torch.float64)
        for k, x in differences.items()
    }
    if not data or repeats < 1:
        raise ValueError("Supply data and positive resample count")
    if any(
        x.ndim != 2 or min(x.shape) < 1 or not x.isfinite().all() for x in data.values()
    ):
        raise ValueError("Expected finite paired outcome matrices")
    if len({x.shape[0] for x in data.values()}) != 1:
        raise ValueError("All outcomes must use the same independent units")
    values = torch.cat(list(data.values()), -1)
    units = len(values)
    rng = torch.Generator().manual_seed(seed)
    boot = []
    for start in range(0, repeats, 1024):
        draws = torch.randint(units, (min(1024, repeats - start), units), generator=rng)
        weights = torch.zeros_like(draws, dtype=torch.float64)
        weights.scatter_add_(1, draws, torch.ones_like(weights))
        boot.append(weights @ values / units)
    percentiles = torch.quantile(
        torch.cat(boot), values.new_tensor([0.025, 0.975]), dim=0
    )
    result = {}
    offset = 0
    for name, x in data.items():
        end = offset + x.shape[1]
        result[name] = {
            "mean": x.mean(0).tolist(),
            "percentiles": percentiles[:, offset:end].T.tolist(),
            "positive": x.gt(0).sum(0).tolist(),
            "zero": x.eq(0).sum(0).tolist(),
        }
        offset = end
    return {
        "units": units,
        "bootstrap_seed": seed,
        "repeats": repeats,
        "estimates": result,
    }


def paired_blocks(fits, order, *, development, seed, repeats=32768, chunk=48):
    """Report every fit but resample only complete follow-up contrasts.

    Inputs map fit IDs to matching dictionaries of vectors. None denotes an
    undefined measure, e.g. when no descendants survived. Never change the
    set of follow-up blocks by dropping individual missing measurements.
    """
    if (
        not order
        or len(set(order)) != len(order)
        or set(fits) != set(order)
        or not 0 <= development < len(order)
        or chunk < 1
        or repeats < 1
    ):
        raise ValueError("Use all independent fits and at least one follow-up")
    first = fits[order[0]]
    if not first or any(row.keys() != first.keys() for row in fits.values()):
        raise ValueError("Include the same measurements in every block")
    full = {}
    for name in first:
        column, width = [], None
        for key in order:
            value = fits[key][name]
            if value is None:
                column.append(None)
                continue
            x = torch.as_tensor(value, dtype=torch.float64, device="cpu")
            if (
                x.ndim != 1
                or not x.numel()
                or width not in (None, x.numel())
                or not x.isfinite().all()
            ):
                raise ValueError("Use finite vectors of equal length within a measure")
            column.append(x.tolist())
            width = x.numel()
        full[name] = column
    keys = [k for k, v in full.items() if all(x is not None for x in v[development:])]
    estimates = {}
    for start in range(0, len(keys), chunk):
        batch = {k: full[k][development:] for k in keys[start : start + chunk]}
        result = paired_curves(batch, seed=seed, repeats=repeats)
        estimates.update(result["estimates"])
    return {
        "fits": full,
        "seeds": list(order),
        "development": list(order[:development]),
        "estimates": estimates,
        "units": len(order) - development,
        "bootstrap_seed": seed,
        "repeats": repeats,
    }


def label_flips(values, *, seed, repeats=65536):
    """Randomize interchangeable label orientations, keeping paired outcomes together.

    Each row is a unit with an independent random assignment of the two
    labels. All columns share that assignment. Under the label-only null,
    swapping the labels negates all differences in a row. This conditional
    check requires that labels cannot affect any outcome.
    """
    x = torch.as_tensor(values, dtype=torch.float64, device="cpu")
    if x.ndim != 2 or min(x.shape) < 1 or not x.isfinite().all() or repeats < 1:
        raise ValueError(
            "Use a finite matrix of units by outcomes and positive repeats"
        )
    generator = torch.Generator().manual_seed(seed)
    obs = x.mean(0)
    target = obs.abs()
    null = []
    for i in range(0, repeats, 1024):
        count = min(1024, repeats - i)
        signs = 2 * torch.randint(2, (count, len(x)), generator=generator) - 1
        null.append((signs.double() @ x / len(x)).abs())
    magnitude = torch.cat(null)
    largest = magnitude.amax(-1)

    def tail(samples):
        # Include ties up to summation error and the observed orientation.
        limit = target - 32 * torch.finfo(x.dtype).eps * x.abs().amax(0)
        return (((samples >= limit).sum(0).double() + 1) / (repeats + 1)).tolist()

    return {
        "seed": seed,
        "repeats": repeats,
        "units": len(x),
        "observed": obs.tolist(),
        "two_sided": tail(magnitude),
        "maximum_adjusted": tail(largest[:, None]),
        "maximum_95": float(largest.quantile(0.95)),
    }
