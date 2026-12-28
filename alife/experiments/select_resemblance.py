"""Reproduce visible traits through contact and archive every selection step."""

from __future__ import annotations

import argparse
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from time import monotonic

import torch

from alife.experiments.archive import load, save
from alife.experiments.navigation import SEEDS, read
from alife.experiments.resemblance import (
    KINDS,
    TRAITS,
    Assay,
    Design,
    breed,
    cosine,
    foundation,
    reference,
)

DEFAULT = Design()
ROOT = Path("results/navigation/policies")


def observer(root, seed, device):
    path = root / f"hybrid-{seed}.json.gz"
    model, report = read(path, device)
    if report["method"] != "hybrid" or report["seed"] != seed:
        raise ValueError("Wrong navigation network")
    return model, sha256(path.read_bytes()).hexdigest()


def measurements(values, harmful):
    benefit, injury, contact, approach = values.unbind(-1)
    any_contact = benefit + injury
    if (
        not values.isfinite().all()
        or (any_contact < 0).any()
        or (any_contact > 2).any()
        or (any_contact != any_contact.round()).any()
        or not ((contact == 0) | (contact == 1)).all()
        or approach.abs().max() > 1.000001
        or (benefit if harmful else injury).any()
    ):
        raise ValueError("Encounter frequencies or motor outputs are inconsistent")
    return {
        "first": any_contact.to(torch.long).tolist(),
        "hit": contact.bool().tolist(),
        "approach": approach.double().mean(-1).tolist(),
    }


def check_step(row, cfg):
    shape = (cfg.populations, cfg.members)
    exposure = torch.tensor(row["first"])
    hit = torch.tensor(row["hit"])
    approach = torch.tensor(row["approach"], dtype=torch.float64)
    if (
        exposure.shape != shape
        or exposure.dtype != torch.long
        or exposure.min() < 0
        or exposure.max() > 2
        or hit.shape != shape
        or hit.dtype != torch.bool
        or approach.shape != (cfg.populations,)
        or not approach.isfinite().all()
        or approach.abs().max() > 1.000001
    ):
        raise ValueError("Invalid encounter record")
    return hit


def lifecycle(cfg, index, kind, *, assay=None, recorded=None):
    """Reconstruct complete genealogies on CPU from physical contact records."""
    if kind not in KINDS:
        raise ValueError("Unknown selection regime")
    active = kind != "neutral"
    archive = recorded is not None
    if archive and len(recorded) != (cfg.generations if active else 0):
        raise ValueError("Wrong number of selected cohorts")
    genome, genes, ref, base = foundation(cfg, index)

    def census():
        return {k: v.mean().item() for k, v in cosine(genes, ref).items()}

    observations = []
    history = [census()]
    for t in range(cfg.generations):
        stream = base.fork(str(t))
        hit = None
        if active:
            if archive:
                row = recorded[t]
            else:
                surface = reference(ref, stream, kind).expand_as(genes["visible"])
                x = assay.measure(
                    cfg.seed,
                    ("exposure", str(index), str(t)),
                    surface,
                    genes["visible"],
                    reset=kind == "reset",
                    harmful=kind == "harmful",
                )
                row = measurements(x, kind == "harmful")
            hit = check_step(row, cfg)
            observations.append(row)
        genes, _ = breed(genome, genes, cfg, stream, hit)
        history.append(census())
    return {
        "history": history,
        "events": observations,
        "reference": ref.tolist(),
        "descendants": {k: genes[k].tolist() for k in TRAITS},
    }


def selection(cfg, index, kind, source, out, assay, *, resume, audit):
    path = out / f"{kind}-{SEEDS[index]}.json.gz"
    meta = {
        "config": asdict(cfg),
        "index": index,
        "fit": SEEDS[index],
        "kind": kind,
        "source": source,
    }
    cached = audit or (resume and path.exists())
    if cached:
        packet = load(path)
        if packet["settings"] != meta:
            raise ValueError("Wrong selection reference")
        replay = lifecycle(cfg, index, kind, recorded=packet["data"]["events"])
        if replay != packet["data"]:
            raise ValueError("Failed to replay selection")
    else:
        data = lifecycle(cfg, index, kind, assay=assay)
        packet = {
            "settings": meta,
            "device": str(assay.device),
            "torch": str(torch.__version__),
            "graph": assay.capture,
            "data": data,
        }
        save(path, packet)
    return packet["data"]


def study(
    root,
    out,
    device,
    *,
    cfg=DEFAULT,
    seeds=SEEDS,
    kinds=KINDS,
    resume=False,
    audit=False,
    graph=False,
):
    started = monotonic()
    for seed in seeds:
        brain, digest = observer(root, seed, device)
        assay = Assay(brain, cfg.passage(), device, graph=graph)
        for kind in kinds:
            r = selection(
                cfg,
                SEEDS.index(seed),
                kind,
                digest,
                out,
                assay,
                resume=resume,
                audit=audit,
            )
            print(
                seed,
                kind,
                "final similarity",
                *[round(r["history"][-1][k], 5) for k in TRAITS],
                "seconds",
                round(monotonic() - started, 1),
                flush=True,
            )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", default="cpu")
    p.add_argument("--seeds", type=int, nargs="+", choices=SEEDS, default=SEEDS)
    p.add_argument("--kinds", nargs="+", choices=KINDS, default=KINDS)
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--out", type=Path, default=Path("runs/resemblance/selection"))
    p.add_argument("--graph", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--audit", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(2)
    study(**vars(args))


if __name__ == "__main__":
    main()
