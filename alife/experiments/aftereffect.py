"""Test how an interrupted visual approach influences a later unrelated choice."""

from __future__ import annotations

import argparse
import hashlib
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from pathlib import Path
from time import monotonic

import torch

from alife.analysis.crossover import effects, policy_difference, tape
from alife.analysis.estimates import paired_curves
from alife.analysis.interventions import intercept
from alife.experiments import escape
from alife.experiments.archive import load, save
from alife.experiments.evaluate_escape import Assay, Encounter, Pathway

ROOT = Path("results/escape/policies")
CHANNELS = ("pool", "drive")
TESTS = ("new", "familiar")
PATHS = ("approach", "retreat")
BOOT = 163151


@dataclass(frozen=True)
class Design:
    pairs: int = 1024
    presentation: int = 163031
    test: int = 163037
    delays: tuple[int, ...] = (0, 1, 3, 7, 15, 31)

    def __post_init__(self):
        if (
            self.pairs < 2
            or self.presentation == self.test
            or not self.delays
            or self.delays != tuple(sorted(set(self.delays)))
            or self.delays[0] < 0
            or self.delays[-1] > 96
        ):
            raise ValueError("Use independent scenes and ordered gaps of 0 to 96 ticks")

    def order(self):
        for t in range(-3, 1):
            yield "cue", t
        for gap in range(self.delays[-1] + 1):
            if gap in self.delays:
                for material in TESTS:
                    yield material, gap
            if gap < self.delays[-1]:
                yield "blank", gap


DEFAULT = Design()


@dataclass
class Record:
    outputs: dict
    before: dict
    probability: dict


def paired_observation(obs, n):
    if any(not torch.equal(v[:n], v[n:]) for v in obs.values()):
        raise ValueError("An earlier outcome changed a physical measurement")
    if obs["feedback"].any() or obs["velocity"].any() or obs["fatigue"].any():
        raise ValueError("Expected no new touch, effort or body motion")
    return obs


class Presentation:
    """Materialize the input sequences under forced rest, independent of the donor.

    Fork each final choice off the uninterrupted rest trajectory. Its signals
    and next private state are discarded before continuing with another gap.
    """

    @torch.no_grad()
    def __init__(self, model, design=DEFAULT, device="cpu"):
        source = Encounter(Assay(design.pairs, pair_seed=design.presentation), device)
        other = Encounter(Assay(design.pairs, pair_seed=design.test), device)
        self.design = design
        self.model = model
        self.order = tuple(design.order())
        self.rest = source.data.layout.zeros(dtype=torch.long)
        self.directions = (other.bearing @ other.course.body.directions[1:].T)[
            : design.pairs
        ]
        prior = source.histories(model, (8,))[8]
        self.initial = prior.memory
        other.familiar = source.familiar
        self.views = {}
        for path in PATHS:
            trial = Pathway(path)
            fields = source.path(prior, trial)
            source.verify(prior, trial, fields)
            body = prior.body
            views = {}
            for t in range(-3, 1):
                scene = source.frame(fields, t)
                obs = source.course.eye.observe(scene, body)
                views["cue", t] = paired_observation(obs, design.pairs)
                _, body, events = source.course.advance(
                    scene, body, {"motor": self.rest}, prior.tick + 3 + t
                )
                if events["touch"].any() or not torch.equal(
                    body["position"], prior.body["position"]
                ):
                    raise ValueError(
                        "The presentation must end before contact with a resting body"
                    )
            # Empty frames have no velocity, effort, tactile or optical input.
            empty = {
                **fields,
                "surfaces.active": torch.zeros_like(fields["surfaces.active"]),
            }
            views["blank"] = paired_observation(
                source.course.eye.observe(empty, body), design.pairs
            )
            if any(v.any() for v in views["blank"].values()):
                raise ValueError("Expected a completely empty measurement")
            for name in TESTS:
                scene = other.path(prior, Pathway(novel=name == "new"))
                views[name] = paired_observation(
                    other.course.eye.observe(scene, body), design.pairs
                )
            self.views[path] = views
        for key in (("cue", 0), "blank", *TESTS):
            a, b = [self.views[p][key] for p in PATHS]
            if a.keys() != b.keys() or any(not torch.equal(a[k], b[k]) for k in a):
                raise ValueError(
                    "Both presentations must end and be tested identically"
                )

    @torch.no_grad()
    def run(self, path, donor=None, *, intervention="intact"):
        model = self.model
        memory = self.initial
        views = self.views[path]
        out = Record({}, {}, {})
        context = (
            nullcontext()
            if donor is None
            else intercept(model.regulator, tape(donor.outputs, self.order, CHANNELS))
        )
        with context:
            for key in self.order:
                kind, t = key
                obs = views[key if kind == "cue" else kind]
                result = model.step(
                    obs, memory, {}, forced=self.rest, intervention=intervention
                )
                out.outputs[key] = {k: result.memory[k] for k in CHANNELS}
                if kind in TESTS:
                    if t >= 3 and memory["panoramas"].any():
                        raise ValueError(
                            "A previous image survived the three-frame buffer"
                        )
                    out.before[t] = memory["pool"]
                    out.probability[key] = result.signals["logits"].double().softmax(-1)
                else:
                    memory = result.memory
        return out

    @torch.no_grad()
    def cross(self):
        natural = {k: self.run(k) for k in PATHS}
        cells = {}
        silent = {}
        for path in PATHS:
            for donor in PATHS:
                r = self.run(path, natural[donor])
                if path == donor and any(
                    not torch.equal(r.probability[k], v)
                    for k, v in natural[path].probability.items()
                ):
                    raise ValueError("Self-replay changed the motor distribution")
                cells[path, donor] = r
            silent[path] = self.run(path, intervention="no_binding")
        return cells, silent


def split(x):
    gain, injury = x.chunk(2)
    return {"gain": gain, "injury": injury, "interaction": injury - gain}


def statistics(presentation, cells, silent):
    """Keep the sign until every matched difference has been taken."""
    a, r = PATHS
    output = {}
    for gap in presentation.design.delays:
        data = {}
        before = cells[a, a].before[gap].double() - cells[r, r].before[gap].double()
        for label, vector in split(before).items():
            data[f"pools.{label}.maximum"] = vector.abs().amax(-1)
            for i, v in enumerate(vector.unbind(-1)):
                data[f"pools.{label}.signed{i}"] = v
        for material in TESTS:
            key = (material, gap)
            values = [
                cells[left, right].probability[key] for left in PATHS for right in PATHS
            ]
            changes = effects(*values)
            torch.testing.assert_close(
                changes.replay + changes.presentation, changes.total, atol=1e-14, rtol=0
            )
            blocked = silent[a].probability[key] - silent[r].probability[key]
            for name, value in (
                ("total", changes.total),
                ("regulation", changes.replay),
                ("presentation", changes.presentation),
                ("no_binding", blocked),
            ):
                for label, delta in split(value).items():
                    for measure, v in policy_difference(
                        delta, presentation.directions
                    ).items():
                        data[f"{material}.{name}.{label}.{measure}"] = v
            for condition, p in zip(
                ("approach", "retreat"), (values[0], values[-1]), strict=True
            ):
                for label, v in split(1 - p[..., 0]).items():
                    data[f"{material}.{condition}.{label}.active"] = v
        names = tuple(data)
        block = torch.stack(list(data.values()), -1).squeeze(1).cpu()
        if (
            block.shape != (presentation.design.pairs, len(names))
            or not block.isfinite().all()
        ):
            raise ValueError(
                "Expected one finite set of measurements per paired history"
            )
        row = block.mean(0)
        for j, k in enumerate(names):
            output.setdefault(k, []).append(row[j].item())
            if k.endswith(".magnitude"):
                output.setdefault(k + ".above_01", []).append(
                    (block[:, j] > 0.01).double().mean().item()
                )
    return output


def measure(model, design=DEFAULT, device="cpu"):
    presentation = Presentation(model, design, device)
    cells, silent = presentation.cross()
    return statistics(presentation, cells, silent)


def summarize(fits, *, repeats=32768):
    if not fits or any(set(r) != set(escape.MODES) for r in fits):
        raise ValueError("Require complete pairs of both eyes")
    keys = tuple(fits[0]["history"])
    if any(set(scores) != set(keys) for r in fits for scores in r.values()):
        raise ValueError("Use the same measurements for every trained model")
    contrasts = {}
    for k in keys:
        h, s = [
            torch.tensor([r[mode][k] for r in fits], dtype=torch.float64)
            for mode in escape.MODES
        ]
        for label, v in (
            ("history", h),
            ("snapshot", s),
            ("history_minus_snapshot", h - s),
        ):
            contrasts[f"{label}.{k}"] = v
    return paired_curves(contrasts, seed=BOOT, repeats=repeats)


def study(
    out,
    device="cpu",
    *,
    root=ROOT,
    seeds=escape.SEEDS,
    modes=escape.MODES,
    design=DEFAULT,
    resume=False,
    audit=False,
):
    if (
        not seeds
        or len(set(seeds)) != len(seeds)
        or not modes
        or len(set(modes)) != len(modes)
    ):
        raise ValueError("Use distinct actor and eye settings")
    rows = []
    for seed in seeds:
        fit = {}
        for mode in modes:
            start = monotonic()
            name = f"{mode}-{seed}.json.gz"
            source = root / name
            path = out / name
            settings = {
                "actor": hashlib.sha256(source.read_bytes()).hexdigest(),
                "eye": load(source)["eye"],
                "seed": seed,
                "mode": mode,
                "design": {**asdict(design), "delays": list(design.delays)},
                "path": asdict(Pathway()),
                "channels": list(CHANNELS),
            }
            if resume and not audit and path.exists():
                record = load(path)
                if record["settings"] != settings:
                    raise ValueError("The stored design, trained eye or actor changed")
            else:
                model = escape.read(root, mode, seed, device=device)
                record = {
                    "settings": settings,
                    "device": str(device),
                    "torch": str(torch.__version__),
                    "statistics": measure(model, design, device),
                }
                if audit:
                    if load(path) != record:
                        raise ValueError("Measurements differ on replay")
                else:
                    save(path, record)
            entry = record["statistics"]
            fit[mode] = entry
            i = design.delays.index(3) if 3 in design.delays else 0
            print(
                seed,
                mode,
                "gap",
                design.delays[i],
                *[
                    round(entry[f"new.{arm}.interaction.magnitude"][i], 8)
                    for arm in ("total", "regulation", "presentation", "no_binding")
                ],
                "seconds",
                round(monotonic() - start, 1),
                flush=True,
            )
        rows.append(fit)
    if (
        tuple(seeds) == escape.SEEDS
        and tuple(modes) == escape.MODES
        and design == DEFAULT
    ):
        report = {
            "seeds": list(seeds),
            "delays": list(design.delays),
            "pilot": rows[0],
            "main": summarize(rows[1:]),
        }
        path = out / "summary.json"
        if audit:
            if report != load(path):
                raise ValueError("Summary differs on replay")
        else:
            save(path, report)
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("runs/aftereffect"))
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--device", default="cpu")
    p.add_argument(
        "--seeds", type=int, nargs="+", choices=escape.SEEDS, default=escape.SEEDS
    )
    p.add_argument("--modes", nargs="+", choices=escape.MODES, default=escape.MODES)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--audit", action="store_true")
    torch.set_num_threads(2)
    study(**vars(p.parse_args()))
