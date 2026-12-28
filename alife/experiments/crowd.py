"""Release inherited markings into a field with freely ordered encounters."""

from __future__ import annotations

import argparse
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from time import monotonic

import torch

from alife.experiments.archive import load, save
from alife.experiments.discovery import genome_for
from alife.experiments.markings import (
    FOCAL,
    OTHERS,
    RESIDENTS,
    SLOTS,
    Study,
    build,
    start,
)
from alife.experiments.navigation import SEEDS
from alife.experiments.resemblance import breed, foundation
from alife.experiments.select_resemblance import DEFAULT, ROOT, observer

SEED = 141017
PLACES = ("one", "four")
SCENES = ("intact", "foreign", "blank", "double")
ORIGINS = ("selected", "neutral")
MEASURES = ("take", "touch", "payments", "loss", "benefit", "spent", "moves", "net")
CLOCKS = ("first_paid", "first_gain")


def ancestry(source, reference, seed, kind, digest, cfg=DEFAULT):
    """Load the selected descendants. Replay neutral parent draws out to 512."""
    index = SEEDS.index(seed)
    path = source / f"{kind}-{seed}.json.gz"
    archive = load(path)
    args = archive["settings"]
    paths = [
        reference / "selection" / f"{k}-{seed}.json.gz" for k in ("stable", "neutral")
    ]
    hashes = [sha256(p.read_bytes()).hexdigest() for p in paths]
    neutral = load(paths[1])
    if (
        kind not in ("ordinary", "double")
        or args["kind"] != kind
        or args["cfg"] != asdict(cfg)
        or args["fit"] != seed
        or args["sources"][0] != hashes[0]
        or neutral["settings"]["source"] != digest
        or load(paths[0])["settings"]["source"] != digest
    ):
        raise ValueError("Incompatible population or trained observer")
    _, genes, background, stream = foundation(cfg, index)
    genome = genome_for(cfg, kind)
    for t in range(4 * cfg.generations):
        genes, _ = breed(genome, genes, cfg, stream.fork(str(t)), None)
        if (
            t + 1 == cfg.generations
            and kind == "ordinary"
            and (
                any(
                    x.tolist() != neutral["data"]["descendants"][k]
                    for k, x in genes.items()
                )
                or background.tolist() != neutral["data"]["reference"]
            )
        ):
            raise ValueError("Neutral history failed to reproduce")
    selected = torch.tensor(archive["data"]["final"]["visible"])
    if selected.shape != genes["visible"].shape:
        raise ValueError("Missing descendants")
    torch.testing.assert_close(selected.norm(dim=-1), torch.ones_like(selected[..., 0]))
    return (
        background,
        {"selected": selected, "neutral": genes["visible"]},
        [*hashes, sha256(path.read_bytes()).hexdigest()],
    )


def place(state, reference, marks, placement, scene):
    """Set only the exterior markings. Returns a new material array."""
    surface = state.groups[OTHERS].body["material"].clone()
    if marks.ndim != 3 or placement not in PLACES or scene not in SCENES:
        raise ValueError("Unexpected assignment or marking shape")
    n, members, channels = marks.shape
    count = SLOTS // 2
    if (
        members % count
        or surface.shape != (n * members, SLOTS, channels)
        or reference.shape != (n, 1, channels)
    ):
        raise ValueError(
            "Expected one reference and four equally sized blocks per population"
        )
    if scene == "foreign":
        reference = reference.roll(-1, 0)
    surface[:, ::2] = reference.expand_as(marks).reshape(-1, 1, channels)
    for i in range(1 if placement == "one" else count):
        surface[:, 2 * i + 1] = marks.roll(-i * (members // count), 1).flatten(0, 1)
    return surface


def measure(step, neighbors, efficiency):
    r = step.records[FOCAL]
    e = r.events
    touch = e["contacts_by_slot"][:, 0, neighbors]
    paid = e["paid_by_slot"][:, 0, neighbors]
    incoming = e["received_by_slot"][:, 0, neighbors]
    spent, benefit, loss = (e[k][:, 0] for k in ("spent", "earned", "paid"))
    checks = torch.stack(
        [
            touch.sum(-1) != e["contacts"][:, 0],
            (loss - paid.sum(-1)).abs() > 1e-7,
            (benefit - incoming.sum(-1) * efficiency).abs() > 1e-7,
            (paid[:, ::2] != 0).any(-1),
            (incoming[:, 1::2] != 0).any(-1),
            ((paid + incoming > 0) & ~touch).any(-1),
            e["food"][:, 0] != 0,
            e["overflow"][:, 0] != 0,
        ],
        -1,
    )
    return torch.stack(
        [
            paid[:, 1],
            touch[:, 1],
            paid[:, 1] > 0,
            loss,
            benefit,
            spent,
            r.actions["motor"][:, 0] != 0,
            benefit - loss - spent,
            checks.any(-1),
        ],
        -1,
    )


@torch.inference_mode()
def collect(sim, cfg, reference, marks, placement, scene):
    sim.habitat.record_pairs = True
    sim.groups[FOCAL].controller.intervention = (
        "no_spectrum" if scene == "blank" else "intact"
    )
    state = start(sim, cfg)
    state.groups[OTHERS].body["material"] = place(
        state, reference, marks, placement, scene
    )
    neighbors = sim.habitat.partner_slices(state)[OTHERS]
    rows = []
    for _ in range(cfg.steps):
        step = sim(state)
        rows.append(measure(step, neighbors, sim.habitat.cfg.efficiency))
        state = step.state
    values = torch.stack(rows).cpu()
    if (
        not all(p.alive.all() for p in state.groups.values())
        or values[..., -1].any()
        or not values.isfinite().all()
    ):
        raise ValueError("An invalid transfer, energy balance or death occurred")
    # Use double precision only for the observer's lifetime totals.
    totals = values[..., :-1].double().sum(0)
    data = {k: x.tolist() for k, x in zip(MEASURES, totals.unbind(-1), strict=True)}
    t = torch.arange(cfg.steps)[:, None]
    for k, column in zip(CLOCKS, ("take", "benefit"), strict=True):
        x = values[..., MEASURES.index(column)]
        data[k] = torch.where(x > 0, t, cfg.steps).amin(0).tolist()
    return data


def check(cfg, data):
    if set(data) != set(MEASURES + CLOCKS):
        raise ValueError("Missing or extra measures")
    x = {k: torch.as_tensor(v, dtype=torch.float64) for k, v in data.items()}
    for k, v in x.items():
        if (
            v.shape != (cfg.worlds,)
            or not v.isfinite().all()
            or (k != "net" and v.min() < 0)
        ):
            raise ValueError(f"Invalid world measurements for {k}")
    for k in ("touch", "payments", "moves", *CLOCKS):
        if x[k].max() > cfg.steps or not x[k].eq(x[k].round()).all():
            raise ValueError("Invalid count or event time")
    p, g = x["first_paid"], x["first_gain"]
    paid = p < cfg.steps
    if (
        not paid.eq(x["take"] > 0).all()
        or not paid.eq(x["payments"] > 0).all()
        or not (g < cfg.steps).eq(x["benefit"] > 0).all()
        or (x["payments"] > x["touch"]).any()
        or (x["payments"] * (cfg.recovery + 1) > cfg.steps - p + cfg.recovery).any()
        or (x["take"] > x["loss"] + 1e-7).any()
        or (x["take"] > x["payments"] * RESIDENTS.flux + 1e-6).any()
        or (x["take"] + 1e-6 < x["payments"] * RESIDENTS.flux / SLOTS).any()
    ):
        raise ValueError("Inconsistent transfer timing, contacts or payments")
    torch.testing.assert_close(
        x["spent"], cfg.steps * cfg.basal + cfg.work * x["moves"], rtol=0, atol=1e-7
    )
    torch.testing.assert_close(
        x["net"], x["benefit"] - x["loss"] - x["spent"], rtol=0, atol=1e-6
    )
    return {
        **{k: x[k] for k in MEASURES},
        "ever_touch": (x["touch"] > 0).double(),
        "ever_paid": paid.double(),
        "before": (p < g).double(),
        "same": (paid & (p == g)).double(),
        "after": (paid & (p > g)).double(),
        "none": (~paid).double(),
    }


def study(
    root, source, reference, out, device, *, seeds=SEEDS, resume=False, audit=False
):
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("Expected distinct navigator fits")
    records = {}
    begin = monotonic()
    for seed in seeds:
        index = SEEDS.index(seed)
        cfg = Study(worlds=DEFAULT.worlds, seed=SEED + index, exposure=1)
        brain, digest = observer(root, seed, device)
        sim = build(cfg, brain, "fixed").to(device)
        for kind, scenes in (("ordinary", SCENES[:-1]), ("double", SCENES[-1:])):
            background, marks, sources = ancestry(source, reference, seed, kind, digest)
            for scene in scenes:
                for placement in PLACES:
                    for origin in ORIGINS:
                        row = marks[origin]
                        meta = {
                            "fit": seed,
                            "policy": digest,
                            "sources": sources,
                            "field": asdict(cfg),
                            "body": asdict(RESIDENTS),
                            "scene": scene,
                            "placement": placement,
                            "origin": origin,
                            "steps": cfg.steps,
                            "mutation": kind,
                            "markings": sha256(
                                bytes(
                                    row.contiguous()
                                    .view(torch.uint8)
                                    .flatten()
                                    .tolist()
                                )
                            ).hexdigest(),
                        }
                        dest = out / f"{scene}-{placement}-{origin}-{seed}.json.gz"
                        cached = audit or (resume and dest.exists())
                        if cached:
                            packet = load(dest)
                            if packet["settings"] != meta:
                                raise ValueError(
                                    f"Wrong source or intervention in {dest}"
                                )
                            data = packet["data"]
                        else:
                            data = collect(
                                sim,
                                cfg,
                                background.to(device),
                                row.to(device),
                                placement,
                                scene,
                            )
                        measured = check(cfg, data)
                        if not cached:
                            save(
                                dest,
                                {
                                    "settings": meta,
                                    "device": str(device),
                                    "torch": str(torch.__version__),
                                    "data": data,
                                },
                            )
                        records[seed, scene, placement, origin] = measured
                        print(
                            seed,
                            scene,
                            placement,
                            origin,
                            round(float(measured["take"].mean()), 6),
                            "seconds",
                            round(monotonic() - begin, 1),
                            flush=True,
                        )
    return records


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--source", type=Path, default=Path("results/discovery"))
    p.add_argument("--reference", type=Path, default=Path("results/resemblance"))
    p.add_argument("--out", type=Path, default=Path("runs/crowd"))
    p.add_argument("--device", default="cpu")
    p.add_argument("--seeds", nargs="+", type=int, choices=SEEDS, default=SEEDS)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--audit", action="store_true")
    study(**vars(p.parse_args()))
