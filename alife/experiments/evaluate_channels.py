"""Open new chemical paths after evolution and test the history of self-sensing."""

from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path

import torch

from alife.experiments.archive import load, save
from alife.experiments.channels import GROUPS, PATHS, SEEDS, check
from alife.experiments.evaluate_origin import BITS, assays, exchange, measure
from alife.experiments.origin import Design, founders, read

BOOT_SEED = 104053
HOME = {"own": "isolated", "other": "other", "neither": "neither", "both": "coupled"}


def estimate(values):
    x = values.double().flatten()
    return {
        "mean": float(x.mean()),
        "sd": float(x.std(unbiased=False)),
        "min": float(x.min()),
        "max": float(x.max()),
    }


def aggregate(records):
    table = {}
    seeds = sorted({r["seed"] for r in records})
    conditional = []
    for g in GROUPS:
        table[g] = {}
        traits = {}
        for path in PATHS:
            rows = sorted(
                [r for r in records if r["group"] == g and r["paths"] == path],
                key=lambda r: r["seed"],
            )
            if [r["seed"] for r in rows] != seeds:
                raise ValueError("Missing or duplicate population")
            tests = {}
            for k, v in rows[0]["trials"].items():
                tests[k] = {}
                for metric in v:
                    x = torch.tensor(
                        [r["trials"][k][metric] for r in rows], dtype=torch.float64
                    ).flatten()
                    tests[k][metric] = estimate(x)
                    if k == "coupled" and metric == "neighbor":
                        traits[path] = x
            table[g][path] = {"tests": tests, "home": HOME[path]}
        delta = traits["own"] - traits["neither"]
        table[g]["private_minus_none"] = {
            **estimate(delta),
            "differences": delta.tolist(),
        }
        conditional.append(delta)
    diff = torch.stack(conditional).mean(0)
    g = torch.Generator().manual_seed(BOOT_SEED)
    ix = torch.randint(len(diff), (32768, len(diff)), generator=g)
    margins = torch.quantile(diff[ix].mean(1), diff.new_tensor([0.025, 0.975]))
    table["primary"] = {
        **estimate(diff),
        "n": len(diff),
        "differences": diff.tolist(),
        "positive": int((diff > 0).sum()),
        "zero": int((diff == 0).sum()),
        "bootstrap_seed": BOOT_SEED,
        "interval": margins.tolist(),
    }
    return table


def study(root, out, *, seeds=SEEDS, chunk=2):
    blocks = []
    params = None
    for seed in seeds:
        for group in GROUPS:
            for path in PATHS:
                label = f"{group}-{path}-{seed}"
                genes, row = read(root / f"{label}.json.gz")
                check(row, group, path, seed)
                if params is not None and row["design"] != asdict(params):
                    raise ValueError("Mismatched evolutionary conditions")
                params = Design(**row["design"])
                cfg, brain, _ = params.setup(group)
                snapshots = {
                    "coupled": genes,
                    "initial": founders(params, group, seed),
                    "within": exchange(genes, across=False),
                    "across": exchange(genes, across=True),
                }
                data = assays(brain, cfg, snapshots, chunk=chunk, extended=True)
                result = measure(data, cfg, params, extended=True)
                save(out / f"{label}.json.gz", {k: v.tolist() for k, v in data.items()})
                blocks.append(
                    {"group": group, "paths": path, "seed": seed, "trials": result}
                )
                print(
                    label,
                    *[
                        round(sum(result[case]["neighbor"]) / params.worlds, 4)
                        for case in (
                            "coupled",
                            "isolated",
                            "other",
                            "neither",
                            "across",
                        )
                    ],
                    flush=True,
                )
    save(
        out / "summary.json",
        {
            "design": asdict(params),
            "torch": str(torch.__version__),
            "bits": BITS,
            "blocks": blocks,
            "summary": aggregate(blocks),
        },
    )


def audit(out):
    data = load(out / "summary.json")
    if data["bits"] != [list(b) for b in BITS] or data["summary"] != aggregate(
        data["blocks"]
    ):
        raise ValueError("Mismatched factorial results")
    params = Design(**data["design"])
    founders_by_block = {}
    for r in data["blocks"]:
        key = f"{r['group']}-{r['paths']}-{r['seed']}"
        raw = {k: torch.tensor(x) for k, x in load(out / f"{key}.json.gz").items()}
        cfg, _, _ = params.setup(r["group"])
        if measure(raw, cfg, params, extended=True) != r["trials"]:
            raise ValueError("Stored decisions disagree with reports")
        if r["seed"] in founders_by_block:
            torch.testing.assert_close(raw["initial"], founders_by_block[r["seed"]])
        founders_by_block[r["seed"]] = raw["initial"]
    return len(data["blocks"]) * params.worlds


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("runs/channels"))
    p.add_argument("--out", type=Path, default=Path("runs/channels-eval"))
    p.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    p.add_argument("--chunk", type=int, default=2)
    p.add_argument("--audit", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(2)
    if not args.audit:
        study(args.root, args.out, seeds=args.seeds, chunk=args.chunk)
    print("Verified", audit(args.out), "evolved populations.")
