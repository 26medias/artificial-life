"""Can one sense read the effects of two contacts remembered through another?"""

from __future__ import annotations

import argparse
import hashlib
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from time import monotonic

import torch

from alife.analysis.estimates import paired_curves
from alife.core import Layout, RandomStream
from alife.experiments import coincidence as c
from alife.experiments.archive import load, save
from alife.habitats.trails import sense, visit
from alife.neural.memory import Episodes
from alife.spatial import normalize

SENSES = ("light", "odor")
CASES = (
    "ordinary",
    "alone",
    "crowded",
    "flow",
    "near",
    "far",
    "smaller",
    "foreign",
    "absent",
)
MEASURES = ("correct", "signed", "strength", "both")
BOOT = 166151
SCHEDULE = c.Training()


@dataclass(frozen=True)
class Assay:
    worlds: int = 4096
    batch: int = 128
    seed: int = 166031
    scale: float = 8.0

    def __post_init__(self):
        if (
            self.batch < 1
            or self.worlds % self.batch
            or self.worlds < self.batch
            or not 0 < self.scale < 100
        ):
            raise ValueError("Use full batches and a positive memory sharpness")


def contacts(cfg, layout, seed, index):
    """Only the effects reach the record writer. No effects enter an encoder."""
    if layout.slots != 1:
        raise ValueError("Use single individuals")
    rng = RandomStream(seed, layout.device, "contact pair", str(index))
    n = layout.worlds
    identity = normalize(rng.fork("material").normal(n, 2, cfg.window.channels))
    sign = 2 * (rng.fork("first").uniform(n, 1) > 0.5).float() - 1
    past = []
    for i in range(2):
        scene = visit(cfg, identity[:, i], seed, f"{index}.contact.{i}")
        past.append(sense(cfg, scene))
    return past, sign, identity


def probes(cfg, identity, seed, index, case):
    if case not in CASES:
        raise ValueError("Unknown probe")
    rng = RandomStream(seed, identity.device, "contact pair", str(index))
    n = len(identity)
    flow = None
    if case == "smaller":
        cfg = replace(cfg, window=replace(cfg.window, radius=0.05, rays=32), sites=3)
    if case == "crowded":
        cfg = replace(cfg, window=replace(cfg.window, surfaces=10))
    if case == "flow":
        flow = 0.09 * normalize(rng.fork("flow").normal(n, 2))
    if case == "foreign":
        identity = normalize(rng.fork("unrelated").normal(*identity.shape))
    steps = {"near": 1, "far": 5}.get(case, 3)
    query = []
    for i in range(2):
        scene = visit(cfg, identity[:, i], seed, f"{index}.return", steps=steps)
        if case == "alone":
            scene.active[:, 1:] = False
        if case == "absent":
            scene.active[:, 0] = False
        query.append(sense(cfg, scene, flow=flow))
    return query


def remember(records, layout, past, sign):
    state = records.initial(layout)
    valid = layout.founders()
    for code, effect in zip(past, (sign, -sign), strict=True):
        state = records.write(state, code[:, None], effect[..., None], valid)
    return state


def responses(records, state, query, sign):
    # Both probes query the same memory. Neither contributes a new event.
    keys = torch.stack(query, 1)
    answer = records(keys[:, None], state)[:, 0]
    actual = torch.cat([sign, -sign], dim=-1)
    signed = actual * answer[..., 0]
    correct = 0.5 * (signed.sign() + 1)
    return torch.stack(
        (correct.mean(1), signed.mean(1), answer[..., 1].mean(1), correct.prod(1)),
        dim=1,
    )


@torch.inference_mode()
def measure(models, assay=Assay(), *, cfg=c.SCENE, device="cpu", cases=CASES):
    """Stream a batch once across every encoder, retaining only its measurements."""
    if not models:
        return {}
    layout = Layout(assay.batch, 1, torch.device(device))
    keys = next(iter(models.values())).spec.keys
    store = Episodes(keys, 1, 2, scale=assay.scale, recency=0).to(device)
    output = {k: {} for k in models}
    for i in range(assay.worlds // assay.batch):
        past, sign, identity = contacts(cfg, layout, assay.seed, i)
        states = {
            (k, source): remember(
                store, layout, [model[source](x[source]) for x in past], sign
            )
            for k, model in models.items()
            for source in SENSES
        }
        for case in cases:
            query = probes(cfg, identity, assay.seed, i, case)
            for k, model in models.items():
                for target in SENSES:
                    now = [model[target](x[target]) for x in query]
                    for source in SENSES:
                        sample = responses(store, states[k, source], now, sign)
                        label = f"{source}.{target}.{case}"
                        output[k].setdefault(label, []).append(sample.double().mean(0))
    return {
        k: {label: torch.stack(v).tolist() for label, v in row.items()}
        for k, row in output.items()
    }


def reduce(observed, assay):
    expected = {f"{i}.{j}.{name}" for i in SENSES for j in SENSES for name in CASES}
    if set(observed) != expected:
        raise ValueError("Missing or unexpected condition")
    blocks = {}
    for k, v in observed.items():
        x = torch.tensor(v, dtype=torch.float64)
        if (
            x.shape != (assay.worlds // assay.batch, len(MEASURES))
            or not x.isfinite().all()
            or x.abs().max() > 1
            or x[:, [0, 2, 3]].min() < 0
            or (x[:, 3] > x[:, 0]).any()
            or (x[:, 1].abs() > x[:, 2] + 1e-6).any()
            or (k.endswith(".absent") and (x[:, 0] != 0.5).any())
        ):
            raise ValueError("Invalid paired predictions")
        blocks[k] = x.mean(0)
    return {
        f"{i}.{j}.{measure}": [blocks[f"{i}.{j}.{case}"][k].item() for case in CASES]
        for i in SENSES
        for j in SENSES
        for k, measure in enumerate(MEASURES)
    }


def aggregate(rows, *, repeats=32768):
    stats = {}
    for key in rows[0]["together"]:
        views = []
        for mode in c.MODES:
            values = torch.tensor([r[mode][key] for r in rows], dtype=torch.float64)
            views.append(values)
            stats[f"{mode}.{key}"] = values
        stats["paired_difference." + key] = views[0] - views[1]
    return paired_curves(stats, seed=BOOT, repeats=repeats)


def study(
    out,
    *,
    root=Path("runs/coincidence"),
    seeds=c.SEEDS,
    assay=Assay(),
    fit=SCHEDULE,
    device="cpu",
    resume=False,
    audit=False,
):
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("Supply distinct actor seeds")
    start = monotonic()
    models = {}
    for seed in seeds:
        for mode in c.MODES:
            model = c.read(root, seed, mode, fit=fit)
            if audit or not resume or not (out / f"{mode}-{seed}.json.gz").exists():
                models[seed, mode] = model.to(device)
    raw = measure(models, assay, device=device)
    print("Measurement seconds", round(monotonic() - start, 1), flush=True)
    fits = []
    for seed in seeds:
        fitrow = {}
        for mode in c.MODES:
            name = f"{mode}-{seed}.json.gz"
            settings = {
                "seed": seed,
                "mode": mode,
                "assay": asdict(assay),
                "measures": list(MEASURES),
                "weights": hashlib.sha256((root / name).read_bytes()).hexdigest(),
            }
            path = out / name
            if resume and not audit and path.exists():
                data = load(path)
                if data["settings"] != settings:
                    raise ValueError("Different protocol or encoder")
            else:
                data = {
                    "settings": settings,
                    "device": str(device),
                    "torch": str(torch.__version__),
                    "observations": raw[seed, mode],
                }
                if audit and data != load(path):
                    raise ValueError("Predictions differ on replay")
            scores = reduce(data["observations"], assay)
            if not audit and not (resume and path.exists()):
                save(path, data)
            fitrow[mode] = scores
            print(
                seed,
                mode,
                *[
                    round(scores[f"{i}.{j}.correct"][0], 5)
                    for i in SENSES
                    for j in SENSES
                ],
                flush=True,
            )
        fits.append(fitrow)
    if tuple(seeds) == c.SEEDS and assay == Assay() and fit == SCHEDULE:
        report = {
            "cases": list(CASES),
            "seeds": list(seeds),
            "fits": fits,
            "summary": aggregate(fits),
        }
        path = out / "summary.json"
        if audit:
            if report != load(path):
                raise ValueError("Summary differs from measurements")
        else:
            save(path, report)
    return fits


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("runs/coincidence-eval"))
    p.add_argument("--root", type=Path, default=Path("runs/coincidence"))
    p.add_argument("--seeds", type=int, nargs="+", default=c.SEEDS)
    p.add_argument("--device", default="cpu")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--audit", action="store_true")
    torch.set_num_threads(2)
    study(**vars(p.parse_args()))
