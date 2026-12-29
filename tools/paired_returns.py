"""Shared analysis helpers for the two swimming experiments."""

import csv
import io
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from alife.experiments.archive import load, save
from alife.experiments.risk import SEEDS


def collect(script, first, count, workers=3):
    """Run every archived brain on the same set of starting ponds."""

    def evaluate(seed):
        return json.loads(
            subprocess.check_output(["node", script, str(seed), str(first), str(count)])
        )

    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(evaluate, SEEDS))


def inputs(args, root, script, first):
    path = root / "trials.json.gz"
    if args.ingest:
        trials = [load(args.ingest / f"{seed}.json") for seed in SEEDS]
    elif args.replay:
        trials = collect(script, first, 256, args.workers)
    else:
        return load(path)
    if args.check and trials != load(path):
        raise ValueError(f"Replay changed for {script}")
    return trials


def options(parser, root):
    parser.add_argument("--root", type=Path, default=root)
    parser.add_argument("--web", type=Path, default=Path("docs"))
    source = parser.add_mutually_exclusive_group()
    source.add_argument(
        "--ingest", type=Path, help="Directory of Node output files by network"
    )
    source.add_argument(
        "--replay", action="store_true", help="Run the simulations from scratch"
    )
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument(
        "--check", action="store_true", help="Compare with the archive, without writing"
    )
    return parser.parse_args()


def store(path, data, check):
    if check:
        if data != load(path):
            raise ValueError(f"Changed values in {path}")
    else:
        save(path, data)


def table(path, rows, check):
    out = io.StringIO()
    writer = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    if check:
        if path.read_text() != out.getvalue():
            raise ValueError(f"Changed rows in {path}")
    else:
        path.write_text(out.getvalue())


def estimate(x, seed):
    values = np.array(x, dtype=np.float64)
    if values.ndim != 1 or not len(values) or not np.isfinite(values).all():
        raise ValueError("Use one finite paired change per network")
    sampled = np.random.default_rng(seed).choice(values, (32768, len(values)))
    return {
        "mean": float(values.mean()),
        "interval": np.percentile(sampled.mean(1), [2.5, 97.5]).tolist(),
        "positive": int((values > 0).sum()),
        "negative": int((values < 0).sum()),
        "ties": int((values == 0).sum()),
    }


def outcomes(steps):
    """Decode signed decision numbers. The predator only charges from step 13."""
    numbers = np.asarray(steps)
    if not np.issubdtype(numbers.dtype, np.integer) or np.any(
        (np.abs(numbers) < 13) | (np.abs(numbers) > 39)
    ):
        raise ValueError("Expected a bite or a miss on decisions 13–39")
    return numbers > 0


def pairs(a, b):
    """Paired counts and effect of condition A relative to B."""
    if (
        a.shape != b.shape
        or a.ndim != 1
        or a.dtype != bool
        or b.dtype != bool
        or not len(a)
    ):
        raise ValueError("Expected one pair of binary outcomes per starting point")
    return {
        "only_a": int((a & ~b).sum()),
        "only_b": int((b & ~a).sum()),
        "both": int((a & b).sum()),
        "neither": int((~a & ~b).sum()),
        "a": int(a.sum()),
        "b": int(b.sum()),
        "difference_points": 100 * (int(a.sum()) - int(b.sum())) / len(a),
    }
