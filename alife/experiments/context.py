"""Does recent sensory and motor context resolve repeated textures?"""

from __future__ import annotations

import argparse
import hashlib
from dataclasses import asdict, replace
from pathlib import Path
from time import monotonic

import torch

from alife.analysis import routes as a
from alife.analysis.estimates import paired_blocks
from alife.experiments import routes as r
from alife.experiments.archive import load, save
from alife.habitats.routes import SPACES
from alife.neural.context import Lags, SensoryContext
from alife.neural.routes import POLICIES

ROOT, OUT = Path("results/routes"), Path("runs/context")
BOOT, OFFSET = 307201, 100000
KEYS = {
    "current": Lags((), ()),
    "command": Lags((), (1,)),
    "reading": Lags((1,), ()),
    "arrival": Lags(),
    "two": Lags((1, 2), (1, 2)),
    "delayed": Lags((8,), (8,)),
}
CAPACITIES = (32, 200)
SCENES = ("plane.repeated", "volume.repeated", "network.repeated", "plane.distinct")
ARMS = tuple(f"{n}.{k}" for n in CAPACITIES for k in KEYS)
PRIMARY = "plane.repeated.32.arrival-current.plan.success"


def settings(seed, source, design):
    return {
        "seed": seed,
        "source": hashlib.sha256(source.read_bytes()).hexdigest(),
        "design": asdict(design),
        "map": asdict(a.SPEC),
        "scenes": list(SCENES),
        "capacities": list(CAPACITIES),
        "contexts": {
            k: {name: list(lags) for name, lags in asdict(law).items()}
            for k, law in KEYS.items()
        },
        "offset": OFFSET,
    }


def variant(arm, actions):
    size, name = arm.split(".")
    context = (
        None if name == "current" else SensoryContext(a.SPEC.width, actions, KEYS[name])
    )
    spec = replace(
        a.SPEC, capacity=int(size), width=context.width if context else a.SPEC.width
    )
    return spec, context


def dimensions(space, design):
    return (design.explore, design.worlds, len(a.COLUMNS) + space.actions)


def pack(row, shared, space, design):
    """Share physical history. Keep decisions and address changes for every arm."""
    explored = a.decode(row["explore"], torch.Size(dimensions(space, design)))
    if explored[..., 8:].any():
        raise ValueError("Any command must have zero value while full")
    template = {k: v for k, v in row.items() if k != "explore" and k not in POLICIES}
    template["steps"] = a.encode(explored[..., :6])
    if shared is not None and shared != template:
        raise ValueError("Memory changed the exploration or the layout")
    packed = {"matches": a.encode(explored[..., 6:8]), **{k: row[k] for k in POLICIES}}
    return template, packed


def unpack(packed, shared, space, design):
    shape = dimensions(space, design)
    if set(packed) != {"matches", *POLICIES}:
        raise ValueError("Missing memory intervention or post-need trace")
    explored = torch.zeros(shape, dtype=torch.long)
    explored[..., :6] = a.decode(shared["steps"], explored[..., :6].shape)
    explored[..., 6:8] = a.decode(packed["matches"], explored[..., 6:8].shape)
    return {
        **{k: v for k, v in shared.items() if k != "steps"},
        "explore": a.encode(explored),
        **{k: packed[k] for k in POLICIES},
    }


def check_random(row, space, design):
    # Different memory events are allowed. All movements and intake are paired.
    shape = torch.Size((design.steps, design.worlds, len(a.COLUMNS) + space.actions))
    return torch.stack([a.decode(x, shape)[..., :6] for x in row["random"]])


def contrasts(rows):
    out = {
        f"{arm}.{name}": v for arm, report in rows.items() for name, v in report.items()
    }

    def compare(key, left, right):
        for k in (
            "plan.success",
            "plan.shortest",
            "plan-immediate.success",
            "plan-rewired.success",
            "wrong",
            "correct",
            "novel",
            "split",
            "support",
        ):
            x, y = rows[left][k], rows[right][k]
            out[f"{key}.{k}"] = None if x is None or y is None else x - y

    for size in CAPACITIES:
        for k in KEYS:
            if k != "current":
                compare(f"{size}.{k}-current", f"{size}.{k}", f"{size}.current")
        for k in ("command", "reading", "delayed"):
            compare(f"{size}.arrival-{k}", f"{size}.arrival", f"{size}.{k}")
    for k in KEYS:
        compare(f"200-32.{k}", f"200.{k}", f"32.{k}")
    return out


def simulate(model, mixture, scene, seed, design, device):
    kind, texture = scene.split(".")
    space = SPACES[kind]
    shared, rows = None, {}
    for arm in ARMS:
        spec, context = variant(arm, space.actions)
        row = a.sample(
            model,
            mixture,
            space,
            texture,
            seed,
            design=design,
            spec=spec,
            context=context,
            device=device,
        )
        shared, rows[arm] = pack(row, shared, space, design)
    return {"shared": shared, "arms": rows}


def inspect(scene, archive, design):
    space = SPACES[scene.split(".")[0]]
    if set(archive["arms"]) != set(ARMS):
        raise ValueError("Incomplete context comparison")
    rows, reference = {}, None
    for arm in ARMS:
        spec, _ = variant(arm, space.actions)
        row = unpack(archive["arms"][arm], archive["shared"], space, design)
        rows[arm] = a.inspect(row, space, design, spec, details=True)
        random = check_random(row, space, design)
        if reference is not None and not random.equal(reference):
            raise ValueError("Memory changed random movement")
        reference = random
    return contrasts(rows)


def trial(
    seed,
    out,
    *,
    root=ROOT,
    design=a.DESIGN,
    device="cpu",
    resume=False,
    audit=False,
    reproduce=False,
):
    if seed not in r.SEEDS or sum((resume, audit, reproduce)) > 1:
        raise ValueError("Use a registered encoder and a single operation")
    source = root / f"{seed}.json.gz"
    cfg = settings(seed, source, design)
    seeds = {k: v["seed"] + OFFSET for k, v in r.settings(seed)["spaces"].items()}
    mixture, model = r.read(root, seed)
    path = out / f"{seed}.json.gz"
    reuse = audit or reproduce or (resume and path.exists())
    if reuse:
        saved = load(path)
        if saved["settings"] != cfg or set(saved["records"]) != set(SCENES):
            raise ValueError("Changed encoder, context or scene")
    rows, results = {}, {}
    for scene in SCENES:
        if reuse:
            row = saved["records"][scene]
        if not reuse or reproduce:
            new = simulate(
                model, mixture, scene, seeds[scene.split(".")[0]], design, device
            )
            if reproduce and new != row:
                raise ValueError("Sensory context, recognition or actions changed")
            row = new
        metrics = inspect(scene, row, design)
        rows[scene] = row
        results.update({f"{scene}.{k}": v for k, v in metrics.items()})
    if not reuse:
        save(
            path,
            {
                "settings": cfg,
                "records": rows,
                "device": str(device),
                "torch": str(torch.__version__),
            },
        )
    return results


def study(out=OUT, *, seeds=r.SEEDS, repeats=32768, **kwargs):
    if not seeds or len(set(seeds)) != len(seeds) or set(seeds) - set(r.SEEDS):
        raise ValueError("Use distinct encoders from the route experiment")
    rows = {}
    for seed in seeds:
        start = monotonic()
        rows[seed] = trial(seed, out, **kwargs)
        print(
            seed,
            *(
                f"{scene}={rows[seed][scene + '.32.arrival-current.plan.success'][-1]:.5f}"
                for scene in SCENES
            ),
            "seconds",
            round(monotonic() - start, 2),
            flush=True,
        )
    if set(rows) == set(r.SEEDS):
        path = out / "summary.json"
        summary = paired_blocks(
            rows, r.SEEDS, development=0, seed=BOOT, repeats=repeats
        )
        if kwargs.get("audit") or kwargs.get("reproduce"):
            if summary != load(path):
                raise ValueError("Changed context aggregate")
        else:
            save(path, summary)
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument(
        "--seeds", nargs="+", type=int, choices=r.SEEDS, default=r.SEEDS
    )
    parser.add_argument("--device", default="cpu")
    group = parser.add_mutually_exclusive_group()
    for name in ("resume", "audit", "reproduce"):
        group.add_argument("--" + name, action="store_true")
    torch.set_num_threads(1)
    study(**vars(parser.parse_args()))
