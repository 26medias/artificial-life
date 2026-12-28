"""Locate contributions of regulatory activity to experience-dependent movements."""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

import torch

from alife.analysis.interventions import intercept
from alife.experiments.approach import Probe, Return, summarize
from alife.experiments.archive import load, save
from alife.experiments.navigation import SEEDS, read
from alife.habitats.encounters import Passage

GROUPS = ("balanced", "independent", "clustered", "latent")
SEED = 872159
LEVELS = ("drive", "pool")
DELAY = 8
FEEDBACK = Probe.conditioning
TEST = DELAY + FEEDBACK
WINDOWS = {
    "before": (0, FEEDBACK),
    "memory": (FEEDBACK, TEST),
    "return": (TEST, TEST + Probe.horizon),
}
BLOCKS = {
    "_".join(label for j, label in enumerate(WINDOWS) if code & (1 << j)): {
        t
        for j, (a, b) in enumerate(WINDOWS.values())
        if code & (1 << j)
        for t in range(a, b)
    }
    for code in range(1, 8)
}
BLOCKS["early"] = set(range(FEEDBACK, FEEDBACK + 2))
BLOCKS["late"] = set(range(FEEDBACK + 2, TEST))
REPLAYS = ("same", "twin", "within", "average", "first", "last")
OUTCOMES = ("contact", "radial")


def clamp(times):
    def op(t, values):
        if t in times:
            return {k: torch.zeros_like(values[k]) for k in LEVELS}

    return op


def donor(record, mode):
    """Construct an offline trajectory. No recording may extend into the test."""
    if mode not in REPLAYS or len(record) != TEST:
        raise ValueError("Unknown or incomplete replay")

    def replace_signal(t, values):
        if not FEEDBACK <= t < TEST:
            return None

        def change(k):
            x = record[t][k]
            if x.shape[0] % 2:
                raise ValueError("Expected paired donors")
            if mode == "same":
                return x
            if mode == "within":
                return x.unflatten(0, (2, -1)).roll(1, 1).flatten(0, 1)
            other = x.roll(len(x) // 2, 0)
            if mode == "average":
                return 0.5 * (x + other)
            if mode == "twin":
                return other
            if x.shape[-1] != 4:
                raise ValueError("Channel-specific swap requires four levels")
            selected = slice(0, 2) if mode == "first" else slice(2, 4)
            # Unsupplied channels retain endogenous dynamics under the intervention.
            actual = values[k].clone()
            actual[..., selected] = other[..., selected]
            return actual

        return {k: change(k) for k in LEVELS}

    return replace_signal


def measure(probe, model, history, stimulus, *, intervention="intact"):
    response = probe.run(model, history, stimulus, intervention=intervention)
    return {k: response[k].cpu() for k in OUTCOMES}


@torch.no_grad()
def assay(probe, model):
    record = []

    def trace(t, y):
        if t != len(record):
            raise RuntimeError("Unexpected order")
        record.append({k: y[k].clone() for k in LEVELS})

    def acquire(intervention="intact"):
        return probe.histories(model, (DELAY,), intervention=intervention)[DELAY]

    with intercept(model.regulator, trace):
        base = acquire()
    if len(record) != TEST or base.tick != TEST:
        raise RuntimeError("Unmatched acquisition length")
    # The two branches are physically identical before contact feedback.
    for response in record[:FEEDBACK]:
        for x in response.values():
            torch.testing.assert_close(*x.chunk(2), rtol=1e-5, atol=1e-6)
    conditions = {"intact": base}
    for key, times in BLOCKS.items():
        with intercept(model.regulator, clamp(times)):
            conditions["block_" + key] = acquire() if min(times) < TEST else base
    for mode in REPLAYS:
        with intercept(model.regulator, donor(record, mode)):
            changed = acquire()
        if mode == "same":
            torch.testing.assert_close(base.memory, changed.memory, rtol=0, atol=0)
        else:
            conditions["replay_" + mode] = changed
    conditions["working_only"] = replace(
        base,
        memory={**base.memory, "working": conditions["replay_twin"].memory["working"]},
    )
    no_regulation = acquire("no_regulation")
    data = {}
    for label, stimulus in {"novel": Return(novel=True), "familiar": Return()}.items():
        data[label] = {}
        for k, h in conditions.items():
            block = BLOCKS.get(k.removeprefix("block_"), set())
            if not block or max(block) < TEST:
                result = measure(probe, model, h, stimulus)
            else:
                with intercept(model.regulator, clamp(block), start=TEST):
                    result = measure(probe, model, h, stimulus)
            data[label][k] = result
        blocked = measure(
            probe, model, no_regulation, stimulus, intervention="no_regulation"
        )
        torch.testing.assert_close(
            data[label]["block_before_memory_return"], blocked, rtol=0, atol=0
        )
    return data


def report(data, n):
    expected = (
        {"intact", "working_only"}
        | {"block_" + k for k in BLOCKS}
        | {"replay_" + k for k in REPLAYS if k != "same"}
    )
    if set(data) != {"novel", "familiar"}:
        raise ValueError("Expected two return probes")
    rows = {}
    for key, cases in data.items():
        if set(cases) != expected:
            raise ValueError("Missing intervention")
        for d in cases.values():
            if set(d) != set(OUTCOMES) or any(
                x.shape != (2, n) or not x.isfinite().all() for x in d.values()
            ):
                raise ValueError("Bad ledger shape")
            if (
                not ((d["contact"] == 0) | (d["contact"] == 1)).all()
                or d["radial"].abs().max() > 1.00001
            ):
                raise ValueError("Invalid behavior")
        rows[key] = {}
        for k, v in cases.items():
            delta = {s: v[s] - cases["intact"][s] for s in OUTCOMES}
            rows[key][k] = {**summarize(v), "change": summarize(delta)}
    return rows


def study(base, root, out, device, worlds=2048, *, seeds=SEEDS, groups=GROUPS):
    probe = Probe(worlds, device, seed=SEED)
    results = []
    for seed in seeds:
        for group in groups:
            folder = base if group in ("balanced", "latent") else root / group
            mode = "latent" if group == "latent" else "hybrid"
            policy, info = read(folder / f"{mode}-{seed}.json.gz", device)
            if (info["seed"], info["method"], Passage(**info["world"]).prior) != (
                seed,
                mode,
                group if mode == "hybrid" else "balanced",
            ):
                raise ValueError("Unexpected regulator")
            data = assay(probe, policy)
            # Contacts are binary. Store initial projections to six decimals.
            raw = {
                k: {
                    case: {
                        "contact": v["contact"].int().tolist(),
                        "radial": (v["radial"].double() * 1e6).round().int().tolist(),
                    }
                    for case, v in tests.items()
                }
                for k, tests in data.items()
            }
            save(out / f"{group}-{seed}.json.gz", raw)
            measurements = report(decode(raw), worlds)
            results.append({"group": group, "seed": seed, "probes": measurements})
            print(
                seed,
                group,
                *[
                    round(measurements["novel"][label]["contact"]["difference"], 4)
                    for label in (
                        "intact",
                        "block_before_memory_return",
                        "replay_twin",
                        "working_only",
                    )
                ],
                flush=True,
            )
    save(
        out / "summary.json",
        {
            "seed": SEED,
            "worlds": worlds,
            "scale": 1000000,
            "torch": str(torch.__version__),
            "device": str(device),
            "records": results,
        },
    )


def decode(raw):
    return {
        cue: {
            label: {
                k: torch.tensor(v, dtype=torch.float64) / (1e6 if k == "radial" else 1)
                for k, v in data.items()
            }
            for label, data in cases.items()
        }
        for cue, cases in raw.items()
    }


def audit(out):
    saved = load(out / "summary.json")
    if saved["scale"] != 1000000 or saved["seed"] != SEED:
        raise ValueError("Unknown measurement design")
    seen = set()
    for row in saved["records"]:
        fit = f"{row['group']}-{row['seed']}"
        raw = load(out / f"{fit}.json.gz")
        if fit in seen or report(decode(raw), saved["worlds"]) != row["probes"]:
            raise ValueError("Duplicated or inconsistent report")
        seen.add(fit)
    return len(seen)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", type=Path, default=Path("results/navigation/policies"))
    p.add_argument("--root", type=Path, default=Path("results/priors/policies"))
    p.add_argument("--out", type=Path, default=Path("runs/regulation"))
    p.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    p.add_argument("--groups", nargs="+", choices=GROUPS, default=GROUPS)
    p.add_argument("--device", default="cpu")
    p.add_argument("--worlds", type=int, default=2048)
    p.add_argument("--audit", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(2)
    if not args.audit:
        study(
            args.base,
            args.root,
            args.out,
            args.device,
            args.worlds,
            seeds=args.seeds,
            groups=args.groups,
        )
    print("Verified", audit(args.out), "regulation evaluations.")
