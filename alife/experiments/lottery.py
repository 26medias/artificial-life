"""Replicate individual selection using fresh placement, lifetime and parent draws."""

from __future__ import annotations

import argparse
from dataclasses import asdict, replace
from pathlib import Path
from time import monotonic

import torch

from alife.analysis.estimates import paired_estimate
from alife.experiments.archive import load, save
from alife.experiments.maintenance import Design, selection

TAPES = (947011, 947021, 947033, 947047, 947053, 947069, 947083, 947101)
CONDITIONS = tuple(
    (reward, r) for reward in ("paid", "free", "neutral") for r in (0.0, 0.1)
)
BOOTSTRAP = 947151


def metrics(histories, design, blocks):
    values = []
    neutral = None
    for counts in histories:
        if (
            counts.shape != (blocks, len(CONDITIONS), 7, design.replicates)
            or counts.is_floating_point()
            or counts.min() < 0
            or counts.max() > design.population
            or not counts[:, :, 0].eq(design.population // 2).all()
        ):
            raise ValueError("Unexpected sampled census")
        absorbed = counts[:, :, :-1].eq(0) | counts[:, :, :-1].eq(design.population)
        if not torch.equal(counts[:, :, :-1][absorbed], counts[:, :, 1:][absorbed]):
            raise ValueError("A fixed population changed")
        if neutral is not None and not torch.equal(neutral, counts[:, -2:]):
            raise ValueError("Neutral draws do not agree")
        neutral = counts[:, -2:]
        values.append(
            counts[:, :, -1, :].double().transpose(0, 1).flatten(1) / design.population
        )
    y = torch.stack(values)
    result = {"by_fit": y.mean(-1).tolist(), "average": y.mean((0, -1)).tolist()}
    for k, i, j in (
        ("paid_minus_free", 0, 2),
        ("paid_minus_drift", 0, 4),
        ("placement", 1, 0),
    ):
        diff = y[:, i] - y[:, j]
        result[k] = {
            "by_fit": diff.mean(1).tolist(),
            "by_block": diff.mean(0).view(blocks, design.replicates).mean(1).tolist(),
            "conditional": paired_estimate(diff.mean(0), seed=BOOTSTRAP),
        }
    return result


def compute(data, design, tapes, device):
    if (
        design.generations != 384
        or design.seed in tapes
        or len(set(tapes)) != len(tapes)
    ):
        raise ValueError("Use new independent blocks and 384 generations")
    table = torch.tensor(data["table"]).movedim(-1, 2).contiguous()
    results = []
    for seed in tapes:
        _, x = selection(
            table, replace(design, seed=seed), device, treatments=CONDITIONS
        )
        results.append(x[:, ::64].clone())
    return torch.stack(results)


def study(root, out, device, *, tapes=TAPES, resume=False):
    meta = load(root / "summary.json")
    design = Design(**meta["design"])
    seeds = [r["seed"] for r in meta["fits"]]
    histories = []
    start = monotonic()
    for seed in seeds:
        path = out / f"{seed}.json.gz"
        if resume and path.exists():
            item = load(path)
            if (
                item["seed"] != seed
                or item["draws"] != list(tapes)
                or item["design"] != asdict(design)
            ):
                raise ValueError("Unexpected replication file")
            x = torch.tensor(item["counts"])
        else:
            x = compute(load(root / f"{seed}.json.gz"), design, tapes, device)
            save(
                path,
                {
                    "seed": seed,
                    "draws": tapes,
                    "design": asdict(design),
                    "counts": x.tolist(),
                },
            )
        histories.append(x)
        print(
            seed,
            *[
                round(v / design.population, 4)
                for v in x[:, :, -1].double().mean((0, 2)).tolist()
            ],
            "s",
            round(monotonic() - start, 2),
            flush=True,
        )
    save(
        out / "summary.json",
        {
            "device": str(device),
            "torch": str(torch.__version__),
            "design": asdict(design),
            "conditions": CONDITIONS,
            "draws": tapes,
            "seeds": seeds,
            "generation": list(range(0, 385, 64)),
            "summary": metrics(histories, design, len(tapes)),
        },
    )


def audit(out):
    meta = load(out / "summary.json")
    if (
        meta["conditions"] != [list(c) for c in CONDITIONS]
        or meta["generation"] != list(range(0, 385, 64))
        or any(len(set(meta[k])) != len(meta[k]) for k in ("seeds", "draws"))
    ):
        raise ValueError("Invalid replication settings")
    histories = []
    for seed in meta["seeds"]:
        data = load(out / f"{seed}.json.gz")
        if data["seed"] != seed or any(data[k] != meta[k] for k in ("design", "draws")):
            raise ValueError("Invalid block file")
        histories.append(torch.tensor(data["counts"]))
    if (
        metrics(histories, Design(**meta["design"]), len(meta["draws"]))
        != meta["summary"]
    ):
        raise ValueError("Summary disagrees with stored censuses")
    return len(histories) * len(meta["draws"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("results/maintenance"))
    p.add_argument("--out", type=Path, default=Path("runs/lottery"))
    p.add_argument("--device", default="cpu")
    p.add_argument("--audit", action="store_true")
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(2)
    if not args.audit:
        study(args.root, args.out, args.device, resume=args.resume)
    print("Verified", audit(args.out), "blocks of reproductive lotteries.")
