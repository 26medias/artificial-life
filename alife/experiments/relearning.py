"""Assemble independently trained memories and actors in changing encounters."""

from __future__ import annotations

import argparse
import hashlib
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from time import monotonic

import torch

from alife.analysis.estimates import paired_curves
from alife.core import Layout, RandomStream
from alife.experiments import anticipation as a
from alife.experiments import evaluate_revision as e
from alife.experiments import revision as r
from alife.experiments.archive import load, save
from alife.habitats.encounters import plan
from alife.learning.encounters import Course, batch

MODES = (*r.MODES, *e.CONTROLS)
BOOT = 156151
SCALE = 1_000_000
DEFAULT = Path("results")
MEASURES = ("gain", "harm", "moves", "loss")


@dataclass(frozen=True)
class Assay:
    lives: int = 1024
    world_seed: int = 156137
    block: int = 48
    blocks: int = 8
    queries: int = 16

    def __post_init__(self):
        if (
            min(self.lives, self.block, self.queries) < 1
            or self.blocks < 2
            or self.blocks % 2
        ):
            raise ValueError("Use equal blocks before and after a change")

    @property
    def steps(self):
        return self.blocks * self.block

    @property
    def boundary(self):
        return self.steps // 2

    def task(self, law):
        if law not in r.LAWS:
            raise ValueError("Choose a starting law")
        return replace(
            a.TASK, steps=self.steps, motion_probability=float(law == "motion")
        )


def inputs(root, seed, mode):
    if mode not in MODES:
        raise ValueError("Unknown memory design")
    sources = [
        root / "anticipation" / "policies" / f"adaptive-{seed}.json.gz",
        root / "evidence" / "policies" / f"adaptive-{seed - 1000}.json.gz",
    ]
    if mode != "full":
        kind = mode if mode in r.MODES else "leaky"
        sources.append(root / "revision" / "policies" / f"{kind}-{seed + 1000}.json.gz")
    if mode in e.CHOICES:
        sources.append(root / "revision" / "evaluation" / f"{seed + 1000}.json.gz")
    return sources


def assemble(root, seed, mode, device="cpu"):
    actor, source, *memories = inputs(root, seed, mode)
    model = a.read(actor.parent, "adaptive", seed, sources=source.parent)
    if memories:
        kind = mode if mode in r.MODES else "leaky"
        module = r.read(memories[0].parent, seed + 1000, kind, sources=source.parent)
        if module.spec != model.memory.spec or not all(
            torch.equal(module.base.state_dict()[k], v)
            for k, v in model.memory.state_dict().items()
        ):
            raise ValueError("The two modules need the same sensory projection")
        if mode in e.CHOICES:
            data = load(memories[1])
            if (
                data["seed"] != seed + 1000
                or data["assay"] != asdict(e.Assay())
                or data["digests"][kind]
                != hashlib.sha256(memories[0].read_bytes()).hexdigest()
            ):
                raise ValueError("Mismatched calibration")
            controls = data["calibration"][mode]
            best = controls["candidates"][controls["loss"].index(min(controls["loss"]))]
            if controls["selected"] != best or tuple(best) not in e.CHOICES[mode]:
                raise ValueError("Use the best rule from calibration")
            module.intervention = e.Rule(mode, *best)
        model.memory = module
    return model.requires_grad_(False).eval().to(device)


@dataclass(frozen=True)
class QueryStream:
    """Keep the world's latent causes and independently draw new surfaces."""

    world: RandomStream

    def fork(self, name):
        if name in (
            "spectra",
            "effects",
            "polarity",
            "contingency",
            "count",
            "climate",
        ):
            return self.world.fork(name)
        return self.world.fork("unseen").fork(name)


@dataclass(frozen=True)
class Probe:
    signals: torch.Tensor
    positive: torch.Tensor

    def evaluate(self, brain, memory):
        pred, _ = brain.memory(self.signals[:, None], memory)
        correct = torch.where(self.positive, pred[:, 0, :, 0], pred[:, 0, :, 1])
        return -correct.double().log().mean(1)


@dataclass(frozen=True)
class State:
    fields: dict
    body: dict
    memory: dict


def scenes(assay, device):
    layout = Layout(assay.lives, 1, torch.device("cpu"))
    rng = RandomStream(assay.world_seed, "cpu", "encounter", "0").fork("surfaces")
    scenes, probes = {}, {}
    for law in r.LAWS:
        cfg = assay.task(law)
        data, draws = batch(cfg, layout, assay.world_seed, 0)
        q = plan(
            replace(cfg, steps=assay.queries, period=1, surfaces=1),
            layout,
            QueryStream(rng),
        )
        if law == r.LAWS[0]:
            base = data.fields
            common = draws
        else:
            if any(
                not torch.equal(v, base[k])
                for k, v in data.fields.items()
                if k != "plan.good"
            ) or not torch.equal(common, draws):
                raise ValueError("Changing outcomes altered the encounter schedule")
        x = r.evidence.measure(cfg, q["plan.material"], q["plan.velocity"])
        scenes[law] = data.to(device)
        probes[law] = Probe(x.to(device), q["plan.good"].to(device))
    if not torch.equal(*(v.signals for v in probes.values())):
        raise ValueError("Different query observations")
    return scenes, probes, common.to(device)


def branch(state, assay, law, change, scenes, probes):
    """Replace consequences for every current and future surface.

    Surface indices in the window advance at each scheduled release even
    when an earlier pass already caused a contact.
    """
    if change == "stable":
        return state, probes[law]
    if change == "reverse":
        signs = ~scenes[law].fields["plan.good"]
        probe = replace(probes[law], positive=~probes[law].positive)
    elif change == "switch":
        other = next(k for k in r.LAWS if k != law)
        signs = scenes[other].fields["plan.good"]
        probe = probes[other]
    else:
        raise ValueError("Invalid change")
    cfg = assay.task(law)
    i = assay.boundary // cfg.period
    fields = {
        **state.fields,
        "plan.good": signs,
        "positive": signs[:, i : i + cfg.surfaces],
    }
    return replace(state, fields=fields), probe


def phase(course, brain, assay, state, draws, probe, offset, *, capture=None):
    fields, body, memory = state.fields, state.body, state.memory
    sections = []
    for block in range(assay.blocks // 2):
        events = []
        for j in range(assay.block):
            tick = offset + block * assay.block + j
            obs = course.eye.observe(fields, body)
            if capture is not None:
                capture(tick, obs)
            response = brain.step(obs, memory, {}, draw=draws[tick])
            memory = response.memory
            if tick == offset:
                initial = response.actions["motor"]
            if j == assay.block - 1:
                error = probe.evaluate(brain, memory)
            fields, body, event = course.advance(fields, body, response.actions, tick)
            events.append(torch.cat((event["touch"][:, 0], event["effort"]), -1))
        counts = torch.stack(events).sum(0).long()
        score = (error * SCALE).round().long()
        sections.append(torch.cat((counts, score[:, None]), -1))
    return State(fields, body, memory), torch.stack(sections, 1), initial


@torch.inference_mode()
def measure(brain, assay, device, plans=None):
    worlds, probes, draws = scenes(assay, device) if plans is None else plans
    reports = {}
    for law in r.LAWS:
        course = Course(assay.task(law), device)
        data = worlds[law]
        start = State(*course.initial(data), brain.initial(data.layout, {}))
        mid, earlier, _ = phase(course, brain, assay, start, draws, probes[law], 0)
        later = {}
        for change in r.CHANGES:
            fork, probe = branch(mid, assay, law, change, worlds, probes)
            end, after, initial = phase(
                course, brain, assay, fork, draws, probe, assay.boundary
            )
            if change == "stable":
                common = initial
            elif not torch.equal(initial, common):
                raise ValueError("The first action anticipated the hidden change")
            ledger = earlier[:, :, :3].sum(1) + after[:, :, :3].sum(1)
            gain, harm, moves = ledger.unbind(-1)
            net = gain - harm - course.cfg.cost * moves
            torch.testing.assert_close(
                net, end.body["balance"][:, 0], rtol=1e-5, atol=1e-4
            )
            later[change] = after.cpu().tolist()
        reports[law] = {"before": earlier.cpu().tolist(), **later}
    return reports


def scores(raw, assay):
    """Reduce full lives first and validate contact and motor accounting."""
    if set(raw) != set(r.LAWS):
        raise ValueError("Missing encounter rules")
    table = {}
    for law, conditions in raw.items():
        if set(conditions) != {"before", *r.CHANGES}:
            raise ValueError("Missing counterfactual")
        cfg = assay.task(law)
        for change in ("before", *r.CHANGES):
            values = torch.tensor(conditions[change])
            if (
                values.shape != (assay.lives, assay.blocks // 2, len(MEASURES))
                or values.dtype != torch.long
                or values.min() < 0
                or values[..., 2].max() > assay.block
                or values[..., 3].max() > 10 * SCALE
            ):
                raise ValueError("Invalid trajectory")
            if change == "before":
                before = values
                cumulative = values
            else:
                cumulative = torch.cat((before, values), 1)
            total = cumulative[:, :, :2].sum(-1).cumsum(1)
            ceiling = (
                cfg.surfaces
                + (torch.arange(1, total.shape[1] + 1) * assay.block - 1) // cfg.period
            )
            if (total > ceiling).any():
                raise ValueError("More contacts than surfaces")
            gain, harm, moves, loss = values.double().unbind(-1)
            net = gain - harm - cfg.cost * moves
            report = {
                "net": net,
                "gain": gain,
                "harm": harm,
                "moves": moves,
                "loss": loss / SCALE,
            }
            row = {}
            for key, matrix in report.items():
                primary = matrix.mean() if key == "loss" else matrix.sum(1).mean()
                row[key] = [primary.item(), *matrix.mean(0).tolist()]
            row["no_contact"] = [(gain + harm).sum(1).eq(0).double().mean().item()]
            table[f"{law}.{change}"] = row
    for group, changes in (("changed", ("reverse", "switch")), ("stable", ("stable",))):
        sample = [table[f"{law}.{change}"] for law in r.LAWS for change in changes]
        table[f"mean.{group}"] = {
            k: torch.tensor([v[k] for v in sample], dtype=torch.float64)
            .mean(0)
            .tolist()
            for k in sample[0]
        }
    return table


def summarize(records):
    values = {}
    for mode in MODES:
        for condition, metrics in records[0][mode].items():
            for key in metrics:
                name = f"{condition}.{key}"
                values[f"{mode}.{name}"] = [
                    row[mode][condition][key] for row in records
                ]
    contrasts = {}
    for k, v in values.items():
        mode, tail = k.split(".", 1)
        if mode != "leaky":
            contrasts[k] = torch.tensor(
                values[f"leaky.{tail}"], dtype=torch.float64
            ) - torch.tensor(v, dtype=torch.float64)
    return {
        "fits": values,
        "means": {
            k: torch.tensor(v, dtype=torch.float64).mean(0).tolist()
            for k, v in values.items()
        },
        "leaky_minus": paired_curves(contrasts, seed=BOOT, repeats=32768),
    }


def settings(root, seed, mode, assay):
    return {
        "actor": seed,
        "mode": mode,
        "assay": asdict(assay),
        "task": asdict(assay.task("material")),
        "scale": SCALE,
        "columns": list(MEASURES),
        "sources": {
            str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in inputs(root, seed, mode)
        },
    }


def study(
    root,
    out,
    device="cpu",
    *,
    assay=Assay(),
    seeds=a.SEEDS,
    modes=MODES,
    resume=False,
    audit=False,
):
    if (
        not seeds
        or len(set(seeds)) != len(seeds)
        or not modes
        or len(set(modes)) != len(modes)
    ):
        raise ValueError("Use unique fits and modes")
    plans = None
    records = []
    for seed in seeds:
        results = {}
        for mode in modes:
            path = out / f"{mode}-{seed}.json.gz"
            clock = monotonic()
            meta = settings(root, seed, mode, assay)
            existing = audit or (resume and path.exists())
            if existing:
                data = load(path)
                if any(data.get(k) != v for k, v in meta.items()):
                    raise ValueError("Different actor, memory or scene")
            else:
                model = assemble(root, seed, mode, device)
                if plans is None:
                    plans = scenes(assay, device)
                data = {**meta, "lives": measure(model, assay, device, plans)}
            table = scores(data["lives"], assay)
            if not existing:
                save(path, data)
            results[mode] = table
            print(
                seed,
                mode,
                *(
                    f"{k} {table['mean.' + k]['net'][0]:.4f}"
                    for k in ("changed", "stable")
                ),
                "seconds",
                round(monotonic() - clock, 1),
                flush=True,
            )
        records.append(results)
    if tuple(seeds) == a.SEEDS and tuple(modes) == MODES:
        report = {"assay": asdict(assay), "seeds": list(seeds), **summarize(records)}
        path = out / "summary.json"
        if audit:
            if report != load(path):
                raise ValueError("Summary differs from paired trajectories")
        else:
            save(path, report)
    return records


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=DEFAULT)
    p.add_argument("--out", type=Path, default=Path("runs/relearning"))
    p.add_argument("--device", default="cpu")
    p.add_argument("--seeds", type=int, nargs="+", default=a.SEEDS)
    p.add_argument("--modes", choices=MODES, nargs="+", default=MODES)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--audit", action="store_true")
    torch.set_num_threads(2)
    study(**vars(p.parse_args()))
