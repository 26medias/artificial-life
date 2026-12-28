"""Cross every initial exposure, site placement and assignment in evolved pairs."""

from __future__ import annotations

import argparse
import itertools
from dataclasses import replace
from pathlib import Path

import torch

from alife.experiments.archive import load, save
from alife.experiments.origin import (
    CONDITIONS,
    SEEDS,
    Design,
    founders,
    pair_genes,
    read,
)
from alife.learning.signaling import ClearingCourse, Schedule

BITS = tuple(itertools.product((1, -1), repeat=5))
ARMS = (
    "initial",
    "coupled",
    "isolated",
    "opposite",
    "mute_exposed",
    "mute_neighbor",
    "no_self",
    "within",
    "across",
    "far",
    "early",
)
B_SEED = 102611


def factorial(n, device="cpu"):
    assignment, contact, who, left, right = (
        torch.tensor(BITS, dtype=torch.float32, device=device)
        .repeat_interleave(n, 0)
        .unbind(1)
    )
    first = torch.stack([who == 1, who == -1], -1) * contact[:, None]
    top = torch.stack([left, right], -1)
    return Schedule(first, torch.stack([top, -top], -1), assignment[:, None])


def exchange(genes, *, across):
    result = {}
    for k, x in genes.items():
        groups = x.unflatten(1, (-1, 2))
        source, other = groups.unbind(2)
        rolled = other.roll(1, 0 if across else 1)
        result[k] = torch.stack((source, rolled), 2).flatten(1, 2)
    return result


def expose(genes):
    return {k: v.repeat(len(BITS), 1, 1, 1) for k, v in pair_genes(genes).items()}


def outcomes(trace, plan, n, pairs):
    gain = trace.events["touch"][-1, ..., 0].long()
    role = plan.first.ne(0)
    # Integer codes. Bit zero is the exposed success, bit one its neighbor.
    score = torch.where(role, gain, 2 * gain).sum(-1)
    return score.view(len(BITS), n, pairs).permute(1, 0, 2)


def messages(trace, plan, n, pairs):
    # Preserve actual deposits including silence, in chronological base three.
    e = trace.events["release"]
    emissions = (e[..., 0] + 2 * e[..., 1]).long()
    pattern = (
        emissions * (3 ** torch.arange(len(e), device=e.device))[:, None, None]
    ).sum(0)
    roles = torch.where(plan.first[:, :1].ne(0), pattern, pattern.flip(1))
    return roles.view(len(BITS), n, pairs, 2).permute(1, 0, 2, 3)


@torch.no_grad()
def assays(model, cfg, genomes, *, chunk=2, extended=False):
    if chunk <= 0:
        raise ValueError("Use positive evaluation chunks")
    worlds, slots = genomes["coupled"]["afferent"].shape[:2]
    pairs = slots // 2
    habitat = replace(cfg, isolated=False)
    course = ClearingCourse(habitat, "cpu")
    far = ClearingCourse(replace(habitat, distance=3), "cpu")
    early = ClearingCourse(replace(habitat, decision=3), "cpu")
    data = {k: [] for k in (*ARMS, "emissions")}
    if extended:
        data.update({"other": [], "neither": []})
    for start in range(0, worlds, chunk):
        n = min(chunk, worlds - start)
        plan = factorial(n * pairs)

        def expand(key, start=start, n=n):
            return expose({k: v[start : start + n] for k, v in genomes[key].items()})

        actual = expand("coupled")

        def collect(key, env=course, genes=actual, plan=plan, n=n, **kw):
            sample = env.run(model, plan, None, inherited=genes, **kw)
            data[key].append(outcomes(sample, plan, n, pairs))
            return sample

        run = collect("coupled")
        data["emissions"].append(messages(run, plan, n, pairs))
        external = run.events["release"]
        same = course.run(model, plan, None, inherited=actual, donors=external)
        torch.testing.assert_close(same.decisions, run.decisions, rtol=0, atol=0)
        torch.testing.assert_close(same.events, run.events, rtol=0, atol=0)
        collect("opposite", donors=external.roll(plan.layout.worlds // 2, 1))
        collect("isolated", isolated=True)
        if extended:
            collect("other", sense_own=False)
            collect("neither", sense_own=False, isolated=True)
        collect("mute_exposed", emit=plan.first == 0)
        collect("mute_neighbor", emit=plan.first != 0)
        collect("no_self", sense_own=False, donors=external)
        collect("far", env=far)
        collect("early", env=early)
        for name in ("initial", "within", "across"):
            collect(name, genes=expand(name))
    return {k: torch.cat(samples) for k, samples in data.items()}


def measure(data, cfg, params, *, extended=False):
    w = params.worlds
    pairs = params.population // 2
    arms = (*ARMS, "other", "neither") if extended else ARMS
    if set(data) != set(arms) | {"emissions"}:
        raise ValueError("Incomplete trial record")
    results = {}
    for label in arms:
        x = data[label]
        if (
            x.shape != (w, len(BITS), pairs)
            or x.is_floating_point()
            or x.min() < 0
            or x.max() > 3
        ):
            raise ValueError("Invalid paired choices")
        if label in ("isolated", "mute_exposed", "neither"):
            # Matched choices of the neighbor must have opposite consequences.
            neighbor = x // 2
            if not (neighbor[:, :16] + neighbor[:, 16:]).eq(1).all():
                raise ValueError(
                    "The hidden sign reached the neighbor despite isolation"
                )
        results[label] = {
            "exposed": (x % 2).double().mean((1, 2)).tolist(),
            "neighbor": (x // 2).double().mean((1, 2)).tolist(),
        }
    # There is no second source of evidence. Once a receiver gets the
    # opposite trace its entire prechoice history matches the other branch.
    if not (data["coupled"] // 2 + (data["opposite"] // 2).roll(16, 1)).eq(1).all():
        raise ValueError("Replayed neighbor deviates from its donor branch")
    codes = data["emissions"]
    if (
        codes.shape != (w, len(BITS), pairs, 2)
        or codes.is_floating_point()
        or codes.min() < 0
        or codes.max() >= 3**cfg.steps
    ):
        raise ValueError("Invalid release code")
    seq = codes.unsqueeze(-1) // (3 ** torch.arange(cfg.steps)) % 3
    if not torch.equal(seq[:, :16, ..., 0], seq[:, 16:, ..., 0]):
        raise ValueError("Release differs before the latent effect was observed")
    # Did the first outcome ever alter this body's emission sequence?
    changed = (codes[:, :16] != codes[:, 16:]).double().mean((1, 2))
    released = seq.ne(0).double().sum(-1).mean((1, 2))
    for i, role in enumerate(("exposed", "neighbor")):
        results["coupled"][role + "_release"] = released[:, i].tolist()
        results["coupled"][role + "_changed"] = changed[:, i].tolist()
    return results


def aggregate(rows):
    result = {}
    for arm in dict.fromkeys(r["arm"] for r in rows):
        subset = [r for r in rows if r["arm"] == arm]
        measurements = {}
        for test, metrics in subset[0]["trials"].items():
            measurements[test] = {}
            for metric in metrics:
                values = torch.tensor(
                    [r["trials"][test][metric] for r in subset], dtype=torch.float64
                ).flatten()
                measurements[test][metric] = {
                    "mean": float(values.mean()),
                    "sd": float(values.std(unbiased=False)),
                    "min": float(values.min()),
                    "max": float(values.max()),
                }
        p = torch.tensor([r["trials"]["coupled"]["neighbor"] for r in subset]).flatten()
        q = torch.tensor(
            [r["trials"]["opposite"]["neighbor"] for r in subset]
        ).flatten()
        result[arm] = {
            "populations": len(p),
            "strong": int(((p >= 0.9) & (p - q >= 0.75)).sum()),
            "tests": measurements,
        }
    if "siblings" in result and "mixed" in result:

        def index(k):
            return {
                r["seed"]: torch.tensor(
                    r["trials"]["coupled"]["neighbor"], dtype=torch.float64
                )
                for r in rows
                if r["arm"] == k
            }

        a, b = index("siblings"), index("mixed")
        if a.keys() != b.keys():
            raise ValueError("Unmatched comparison")
        d = torch.cat([a[s] - b[s] for s in sorted(a)])
        g = torch.Generator().manual_seed(B_SEED)
        draws = torch.randint(len(d), (32768, len(d)), generator=g)
        bounds = torch.quantile(d[draws].mean(1), d.new_tensor([0.025, 0.975]))
        result["siblings_minus_mixed"] = {
            "differences": d.tolist(),
            "mean": float(d.mean()),
            "positive": int((d > 0).sum()),
            "zero": int((d == 0).sum()),
            "bootstrap_seed": B_SEED,
            "percentiles": bounds.tolist(),
        }
    return result


def audit(out):
    data = load(out / "summary.json")
    params = Design(**data["design"])
    if data["combinations"] != [list(row) for row in BITS] or data[
        "summary"
    ] != aggregate(data["blocks"]):
        raise ValueError("Inconsistent aggregate")
    seen = set()
    for r in data["blocks"]:
        tag = f"{r['arm']}-{r['seed']}"
        raw = load(out / f"{tag}.json.gz")
        _, brain, _ = params.setup(r["arm"])
        if tag in seen or r["loci"] != brain.spec.loci:
            raise ValueError("Duplicate or mismatched run")
        if r["trials"] != measure(
            {k: torch.tensor(x) for k, x in raw.items()},
            params.setup(r["arm"])[0],
            params,
        ):
            raise ValueError("Per-population measurements disagree with records")
        seen.add(tag)
    return len(seen) * params.worlds


def study(root, out, *, seeds=SEEDS, conditions=tuple(CONDITIONS), chunk=2):
    rows = []
    design = None
    for seed in seeds:
        for arm in conditions:
            genes, r = read(root / f"{arm}-{seed}.json.gz")
            if (r["seed"], r["arm"]) != (seed, arm) or (
                design is not None and design != r["design"]
            ):
                raise ValueError("Incompatible intervention comparison")
            design = r["design"]
            params = Design(**design)
            cfg, brain, _ = params.setup(arm)
            snapshots = {
                "coupled": genes,
                "initial": founders(params, arm, seed, r["device"]),
                "within": exchange(genes, across=False),
                "across": exchange(genes, across=True),
            }
            snapshots["initial"] = {k: x.cpu() for k, x in snapshots["initial"].items()}
            raw = assays(brain, cfg, snapshots, chunk=chunk)
            measurements = measure(raw, cfg, params)
            save(out / f"{arm}-{seed}.json.gz", {k: v.tolist() for k, v in raw.items()})
            rows.append(
                {"seed": seed, "arm": arm, "loci": r["loci"], "trials": measurements}
            )
            print(
                seed,
                arm,
                *[
                    round(sum(measurements[v]["neighbor"]) / params.worlds, 4)
                    for v in ("initial", "coupled", "isolated", "opposite", "across")
                ],
                flush=True,
            )
    save(
        out / "summary.json",
        {
            "design": design,
            "torch": str(torch.__version__),
            "device": "cpu",
            "combinations": BITS,
            "blocks": rows,
            "summary": aggregate(rows),
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("runs/origin"))
    p.add_argument("--out", type=Path, default=Path("runs/origin-eval"))
    p.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    p.add_argument(
        "--conditions", nargs="+", choices=CONDITIONS, default=tuple(CONDITIONS)
    )
    p.add_argument("--chunk", type=int, default=2)
    p.add_argument("--audit", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(2)
    if not args.audit:
        study(
            args.root,
            args.out,
            seeds=args.seeds,
            conditions=args.conditions,
            chunk=args.chunk,
        )
    print("Verified", audit(args.out), "populations.")
