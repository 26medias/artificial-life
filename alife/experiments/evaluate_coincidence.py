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
CONTROLS = ("together", "independent", "reflected")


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
def measure(
    models, assay=Assay(), *, cfg=c.SCENE, device="cpu", cases=CASES, reflected=()
):
    """Stream a batch once across every encoder, retaining only its measurements."""
    if not models:
        return {}
    layout = Layout(assay.batch, 1, torch.device(device))
    keys = next(iter(models.values())).spec.keys
    store = Episodes(keys, 1, 2, scale=assay.scale, recency=0).to(device)
    output = {k: {} for k in models}
    for i in range(assay.worlds // assay.batch):
        past, sign, identity = contacts(cfg, layout, assay.seed, i)
        # The same per-individual reflection is used for every odor write
        # and query. It preserves dot products within that sense exactly.
        rng = RandomStream(assay.seed, device, "odor axes", str(i))
        axes = 2 * (rng.uniform(assay.batch, keys) > 0.5).float() - 1

        def encode(k, sense, frames, axes=axes):
            values = [models[k][sense](x[sense]) for x in frames]
            if k in reflected and sense == "odor":
                return [v * axes for v in values]
            return values

        states = {
            (k, source): remember(store, layout, encode(k, source, past), sign)
            for k in models
            for source in SENSES
        }
        for case in cases:
            query = probes(cfg, identity, assay.seed, i, case)
            for k in models:
                for target in SENSES:
                    now = encode(k, target, query)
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


def aggregate(rows, *, repeats=32768, modes=c.MODES):
    stats = {}
    for key in rows[0]["together"]:
        views = []
        for mode in modes:
            values = torch.tensor([r[mode][key] for r in rows], dtype=torch.float64)
            views.append(values)
            stats[f"{mode}.{key}"] = values
        for mode, other in zip(modes[1:], views[1:], strict=True):
            contrast = "paired_difference" if mode == "shuffled" else "minus_" + mode
            stats[contrast + "." + key] = views[0] - other
    return paired_curves(stats, seed=BOOT, repeats=repeats)


def scene_estimates(blocks, *, repeats=32768):
    """Resample shared groups of individuals, holding the trained weights fixed."""
    by_mode = {}
    for mode in CONTROLS:
        v = torch.tensor(blocks[mode], dtype=torch.float64)
        by_mode[mode] = v.mean(0)
    for mode in CONTROLS[1:]:
        by_mode["minus_" + mode] = by_mode["together"] - by_mode[mode]
    return paired_curves(by_mode, seed=166153, repeats=repeats)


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
    controls=False,
):
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("Supply distinct actor seeds")
    modes = CONTROLS if controls else c.MODES
    if controls:
        out = out / "controls"
        assay = replace(assay, seed=166043)
    start = monotonic()
    models = {}
    files = {}
    for seed in seeds:
        for mode in modes:
            trained = "together" if mode == "reflected" else mode
            files[seed, mode] = root / f"{trained}-{seed}.json.gz"
            model = c.read(root, seed, trained, fit=fit)
            if audit or not resume or not (out / f"{mode}-{seed}.json.gz").exists():
                models[seed, mode] = model.to(device)
    raw = measure(
        models, assay, device=device, reflected={(seed, "reflected") for seed in seeds}
    )
    print("Measurement seconds", round(monotonic() - start, 1), flush=True)
    fits = []
    singles = {}
    blocks = {mode: [] for mode in modes}
    for seed in seeds:
        fitrow = {}
        for mode in modes:
            name = f"{mode}-{seed}.json.gz"
            settings = {
                "seed": seed,
                "mode": mode,
                "assay": asdict(assay),
                "measures": list(MEASURES),
                "weights": hashlib.sha256(files[seed, mode].read_bytes()).hexdigest(),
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
            if controls:
                blocks[mode].append(data["observations"]["light.odor.ordinary"])
            if controls and mode in ("together", "reflected"):
                within = {
                    k: v
                    for k, v in data["observations"].items()
                    if k.startswith(("light.light.", "odor.odor."))
                }
                if singles.setdefault(seed, within) != within:
                    raise ValueError("Changing alignment affected same-sense recall")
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
    standard = Assay(seed=166043) if controls else Assay()
    if tuple(seeds) == c.SEEDS and assay == standard and fit == SCHEDULE:
        report = {
            "cases": list(CASES),
            "seeds": list(seeds),
            "fits": fits,
            "summary": aggregate(fits, modes=modes),
        }
        if controls:
            report["scene_blocks"] = scene_estimates(blocks)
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
    p.add_argument(
        "--controls",
        action="store_true",
        help="Repeat on new scenes with independent and reflected odor keys",
    )
    torch.set_num_threads(2)
    study(**vars(p.parse_args()))
