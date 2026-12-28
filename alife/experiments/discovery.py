"""Fork selection at the first successful contact and trace the resulting families."""

from __future__ import annotations

import argparse
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from time import monotonic

import torch

from alife.analysis.ancestry import Descent
from alife.core import Genome, Layout, Trait
from alife.experiments.archive import load, save
from alife.experiments.evaluate_resemblance import REPEATS, SEED
from alife.experiments.navigation import SEEDS
from alife.experiments.resemblance import (
    TRAITS,
    Appearance,
    Assay,
    breed,
    cosine,
    foundation,
)
from alife.experiments.select_resemblance import DEFAULT, ROOT, observer

MODES = ("ordinary", "miss", "copy", "double")
TRANSFER = 139033


def genome_for(cfg, kind):
    if kind == "copy":
        return Genome(**{key: Trait(0.0, shape=(6,)) for key in TRAITS})
    if kind not in MODES:
        raise ValueError("Unknown mutation or priority")
    return Appearance(cfg.mutation * (2 if kind == "double" else 1))


def weights(kind, lineage, hit):
    """Return the successful contacts eligible for reproductive credit."""
    if kind == "miss":
        return hit & (lineage.first >= 0)[:, None]
    return hit


def physical(assay, seed, path, ref, genes):
    marked = genes["visible"]
    values = assay.measure(seed, path, ref.expand_as(marked), marked)
    if not ((values[..., 2] == 0) | (values[..., 2] == 1)).all():
        raise ValueError("Each last surface can make at most one contact")
    return values[..., 2].bool()


def validated(flags, shape):
    x = torch.as_tensor(flags)
    if x.shape != shape or x.dtype != torch.bool:
        raise ValueError("Expected binary contact records")
    return x


def fresh(assay, seed, index, ref, genes):
    return torch.stack(
        [
            physical(assay, seed, ("trial", str(index), str(j)), ref, genes)
            for j in range(REPEATS)
        ]
    )


def record(genes, ref, lineage, major, test):
    values = {
        **lineage.census(),
        "major": major,
        "test": test,
        **{k: v.double().mean(-1) for k, v in cosine(genes, ref).items()},
        "founder_ids": lineage.founders,
        "from_first": lineage.marked,
    }
    return {k: v.tolist() for k, v in values.items()}


def reference_records(root, seed):
    a = root / "selection" / f"stable-{seed}.json.gz"
    b = root / "evaluation" / f"transfer-{seed}.json.gz"
    data = load(a)["data"]
    test = load(b)["data"]["original"]["stable"]
    ref = {
        "genes": data["descendants"],
        "background": data["reference"],
        "hits": torch.tensor([r["hit"] for r in data["events"]]),
        "fresh": torch.tensor([r["hit"] for r in test]),
    }
    hashes = [sha256(f.read_bytes()).hexdigest() for f in (a, b)]
    return ref, hashes


def line(cfg, index, kind, ref, *, assay=None, archived=None):
    """Generate a history or replay all genetic steps from a contact tape."""
    _, genes, background, stream = foundation(cfg, index)
    if background.tolist() != ref["background"]:
        raise ValueError("Wrong background")
    genome = genome_for(cfg, kind)
    steps = cfg.generations if kind == "miss" else 4 * cfg.generations
    layout = Layout(cfg.populations, cfg.members, torch.device("cpu"))
    lineage = Descent.start(layout)
    majority = torch.full((layout.worlds,), -1, dtype=torch.long)
    if archived is not None:
        tape = validated(archived["tape"], (steps, *layout.shape))
    else:
        tape = torch.empty(steps, *layout.shape, dtype=torch.bool)
    check = {}
    for t in range(steps):
        if archived is None:
            tape[t] = physical(
                assay, cfg.seed, ("exposure", str(index), str(t)), background, genes
            )
        hit = tape[t]
        if t < cfg.generations and kind in ("ordinary", "miss"):
            locked = (
                torch.ones_like(hit)
                if kind == "ordinary"
                else (lineage.first < 0)[:, None]
            )
            if ((hit != ref["hits"][t]) & locked).any():
                raise ValueError(f"Matched histories diverged at {t}")
        if t == 0 and not torch.equal(hit, ref["hits"][0]):
            raise ValueError("Founders should be identical")
        majority = torch.where(
            (majority < 0) & (2 * hit.sum(-1) >= cfg.members), t, majority
        )
        genes, ids = breed(
            genome, genes, cfg, stream.fork(str(t)), weights(kind, lineage, hit)
        )
        lineage = lineage.advance(ids, hit)
        if t + 1 not in (cfg.generations, 4 * cfg.generations):
            continue
        label = str(t + 1)
        if archived is not None:
            test = validated(
                archived["checkpoints"][label]["test"], (REPEATS, *layout.shape)
            )
        else:
            key = SEED if t + 1 == cfg.generations else TRANSFER
            test = fresh(assay, key, index, background, genes)
        if (
            kind == "ordinary"
            and t + 1 == cfg.generations
            and (
                any(genes[k].tolist() != ref["genes"][k] for k in TRAITS)
                or not torch.equal(test, ref["fresh"])
            )
        ):
            raise ValueError("Failed to recover the original descendants and contacts")
        check[label] = record(genes, background, lineage, majority, test)
    return {
        "tape": tape.tolist(),
        "checkpoints": check,
        "final": {k: v.tolist() for k, v in genes.items()},
    }


def execute(cfg, index, kind, archive, out, assay, *, resume, audit):
    ref, hashes = archive
    seed = SEEDS[index]
    dest = out / f"{kind}-{seed}.json.gz"
    meta = {
        "cfg": asdict(cfg),
        "kind": kind,
        "fit": seed,
        "sources": hashes,
        "test": TRANSFER,
        "original_test": SEED,
        "repeats": REPEATS,
    }
    if audit or (resume and dest.exists()):
        packet = load(dest)
        if packet["settings"] != meta:
            raise ValueError("Incompatible discovery experiment")
        data = packet["data"]
        repeated = line(cfg, index, kind, ref, archived=data)
        if repeated != data:
            raise ValueError("Ancestry or descendant mismatch")
    else:
        data = line(cfg, index, kind, ref, assay=assay)
        save(
            dest,
            {
                "settings": meta,
                "device": str(assay.device),
                "torch": str(torch.__version__),
                "graph": assay.capture,
                "data": data,
            },
        )
    return data


def study(
    root,
    source,
    out,
    device,
    *,
    cfg=DEFAULT,
    seeds=SEEDS,
    modes=MODES,
    resume=False,
    audit=False,
    graph=False,
):
    start = monotonic()
    for seed in seeds:
        index = SEEDS.index(seed)
        brain, digest = observer(root, seed, device)
        if (
            digest
            != load(source / "selection" / f"stable-{seed}.json.gz")["settings"][
                "source"
            ]
        ):
            raise ValueError("Observer changed")
        assay = Assay(brain, cfg.passage(), device, graph=graph)
        archive = reference_records(source, seed)
        for kind in modes:
            result = execute(
                cfg, index, kind, archive, out, assay, resume=resume, audit=audit
            )
            counts = []
            for v in result["checkpoints"].values():
                rate = torch.tensor(v["test"]).double().mean((0, 2))
                counts.append(int((rate > 0.50).sum()))
            print(
                seed, kind, counts, "seconds", round(monotonic() - start, 1), flush=True
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--source", type=Path, default=Path("results/resemblance"))
    p.add_argument("--out", type=Path, default=Path("runs/discovery"))
    p.add_argument("--device", default="cpu")
    p.add_argument("--seeds", type=int, nargs="+", default=SEEDS, choices=SEEDS)
    p.add_argument("--modes", nargs="+", default=MODES, choices=MODES)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--graph", action="store_true")
    p.add_argument("--audit", action="store_true")
    torch.set_num_threads(2)
    study(**vars(p.parse_args()))
