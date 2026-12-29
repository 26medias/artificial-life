"""Transfer current-trained intake policies to physical contact and shared depletion."""

from __future__ import annotations

import argparse
import base64
import hashlib
from dataclasses import asdict, dataclass
from pathlib import Path
from time import monotonic

import torch

from alife.analysis.estimates import paired_curves
from alife.core import Controller, RandomStream, select
from alife.experiments import hunger as h
from alife.experiments.archive import load, save
from alife.habitats import roaming as r
from alife.neural.sites import categorical

ROOT = Path("results/hunger/policies")
OUT = Path("runs/roaming")
SEEDS = h.SEEDS
BOOT = 189201
SETTINGS = {
    "anchor": (True, 1.0, 1),
    "stride": (False, 1.0, 1),
    "limited_anchor": (True, 0.25, 1),
    "limited_stride": (False, 0.25, 1),
    "shared": (False, 0.25, 8),
}
ARMS = (
    *h.MODES,
    "latent_fixed",
    "grounded_fixed",
    "immediate_fixed",
    "immediate_blocked",
    "immediate_neither",
    "immediate_scrambled",
)
METRICS = ("alive", "attempts", "food", "damage", "starved", "injury", "both")
PRIMARY = "limited_stride.immediate-fixed.lifetime"


@dataclass(frozen=True)
class Design:
    worlds: int = 256
    batches: int = 4
    steps: int = 48
    first: int = 189101

    def __post_init__(self):
        if any(type(x) is not int or x < 1 for x in vars(self).values()):
            raise ValueError("Use complete, positive batches and lifetimes")


DEFAULT = Design()


class Blocked(Controller):
    """Keep contact writes and regulation. Suppress the memory readout."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def initial(self, layout, genes):
        return self.model.initial(layout, genes)

    def forward(self, observations, memory, genes, rng):
        x = observations["sites"]
        draw = rng.uniform(*x.shape[:2], dtype=x.dtype)
        return self.model.step(observations, memory, draw=draw, block_recall=True)


def sensed(arm):
    return arm != "unfelt" and not arm.endswith(("_fixed", "_neither"))


def engine(model, setting, arm, *, regrowth=None, transport=False):
    if arm not in ARMS or setting not in SETTINGS:
        raise ValueError("Unknown condition")
    anchored, default, slots = SETTINGS[setting]
    brain = Blocked(model) if arm.endswith(("_blocked", "_neither")) else model
    return r.build(
        brain,
        slots=slots,
        meal=h.MEAL,
        anchored=anchored,
        regrowth=default if regrowth is None else regrowth,
        stock_shift=(1, 0) if transport else (),
        scramble=arm.endswith("_scrambled"),
        internal=sensed(arm),
    )


def address(x):
    cell = x.floor().long().remainder(8)
    index = cell[..., 0]
    for i in range(1, cell.shape[-1]):
        index = index * 8 + cell[..., i]
    return index


def encode(commands):
    return base64.b64encode(bytes(commands.flatten().tolist())).decode("ascii")


def decode(text, design, setting, *, tips=4):
    data = bytearray(base64.b64decode(text, validate=True))
    shape = (design.steps, design.worlds, SETTINGS[setting][2])
    if len(data) != shape[0] * shape[1] * shape[2] or max(data) > tips:
        raise ValueError("Expected one legal port per decision")
    return torch.frombuffer(data, dtype=torch.uint8).long().view(shape)


class Observer:
    """Rebuild motion, stock and both stores from actions without calling the habitat."""

    def __init__(self, state, setting, arm, *, regrowth=None, transport=False):
        self.anchored, self.regrowth, _ = SETTINGS[setting]
        if regrowth is not None:
            self.regrowth = regrowth
        self.transport = transport
        self.arm = arm
        self.seed = state.seed
        self.t = 0
        pop = state.groups["bodies"]
        self.active = pop.alive
        b = pop.body
        self.offsets = b["offsets"] @ b["basis"]
        self.position = b["position"]
        self.before = r.stores(b)
        self.feedback = torch.zeros_like(self.before)
        self.dim = self.position.shape[-1]
        size = 8**self.dim
        self.stock = state.fields["stock"].view(state.worlds, size)
        self.safe = state.fields["yield"].view(state.worlds, size)
        self.texture = state.fields["texture"]
        self.log = []

    def errors(self, sensor, values):
        return sensor.fork("measurement").normal(*values.shape)

    def check_observation(self, record):
        obs = record.observations
        if set(obs) != {"sites", "internal", "feedback"}:
            raise ValueError("Unexpected receptor inputs")
        rng = RandomStream(
            self.seed, "cpu", "step", str(self.t), "populations", "bodies"
        )
        sensor = rng.fork("sensor")
        field = self.texture
        if self.arm.endswith("_scrambled"):
            field = 2 * sensor.fork("control").uniform(*field.shape) - 1
        pts = address((self.position.unsqueeze(-2) + self.offsets).remainder(8))
        j = torch.arange(len(field))[:, None, None]
        values = field.flatten(1, self.dim)[j, pts]
        noise = self.errors(sensor, values)
        sites = values + 0.025 * noise
        internal = (
            self.before / 12 if sensed(self.arm) else torch.full_like(self.before, 0.5)
        )
        for key, x in (
            ("sites", sites),
            ("feedback", self.feedback),
            ("internal", internal),
        ):
            if not torch.equal(obs[key], select(self.active, x)):
                raise ValueError(f"Incorrect local reading for {key}")
        p = record.signals["probability"]
        chosen = categorical(p, rng.fork("controller").uniform(*p.shape[:2]))
        if not torch.equal(record.actions["intake"], select(self.active, chosen)):
            raise ValueError("Action did not follow the matched draw")

    def step(self, command, actual=None):
        if command.shape != self.active.shape or (command[~self.active] != 0).any():
            raise ValueError("Missing action or movement after death")
        opening = command != 0
        offset = self.offsets.gather(
            -2,
            (command - 1)
            .clamp_min(0)[..., None, None]
            .expand(*command.shape, 1, self.dim),
        ).squeeze(-2)
        contact = (self.position + select(opening, offset)).remainder(8)
        position = self.position if self.anchored else contact
        site = address(contact)
        demand = 5 * opening.float()
        wanted = torch.zeros_like(self.stock).scatter_add_(1, site, demand)
        available = self.stock.gather(1, site)
        amount = (available / wanted.gather(1, site).clamp_min(1.0)).clamp_max(
            1.0
        ) * demand
        remaining = (self.stock - wanted).clamp_min(0.0)
        stock = remaining + self.regrowth * (5 - remaining)
        if self.transport:
            # One step along x advances by a complete slice of the field.
            size = stock.shape[1]
            stock = stock[:, (torch.arange(size) - size // 8).remainder(size)]
        if not torch.allclose(
            (self.stock - remaining).double().sum(1),
            amount.double().sum(1),
            rtol=0,
            atol=3e-6,
        ):
            raise ValueError("Food was created or lost during extraction")
        safe = self.safe.gather(1, site)
        damage = (1 - safe) * amount
        feedback = select(amount > 0, torch.stack((safe, 1 - safe), -1))
        energy, health = self.before.unbind(-1)
        after = torch.stack((energy + amount - 2, health + 1 - damage), -1).clamp(0, 12)
        starved, injured = ((after <= 0) & self.active[..., None]).unbind(-1)
        alive = self.active & ~starved & ~injured
        if actual is not None:
            record = actual.records["bodies"]
            self.check_observation(record)
            body = actual.state.groups["bodies"]
            for name, field in (
                ("touch", feedback),
                ("contact", contact),
                ("after", after),
                ("received", amount),
                ("damage", damage),
            ):
                if not torch.equal(record.events[name], select(self.active, field)):
                    raise ValueError(f"Incorrect physical outcome for {name}")
            if (
                not torch.equal(alive, body.alive)
                or not torch.equal(position[alive], body.body["position"][alive])
                or not torch.equal(after[alive], r.stores(body.body)[alive])
                or not torch.equal(
                    stock, actual.state.fields["stock"].reshape_as(stock)
                )
            ):
                raise ValueError("Incorrect movement, reserves, death or field")
        self.log.append(
            torch.stack(
                (
                    alive,
                    opening,
                    amount,
                    damage,
                    starved & ~injured,
                    injured & ~starved,
                    injured & starved,
                ),
                -1,
            )
            .double()
            .sum((0, 1))
        )
        self.position, self.stock = position, stock
        self.active, self.before, self.feedback = alive, after, feedback
        self.t += 1
        return site, amount, damage, starved & ~injured


@torch.inference_mode()
def sample(
    sim,
    setting,
    arm,
    seed,
    design,
    *,
    saved=None,
    regrowth=None,
    transport=False,
    trace=None,
    monitor=None,
    active=None,
    observer_type=Observer,
):
    state = sim.start(design.worlds, seed=seed)
    observer = observer_type(
        state, setting, arm, regrowth=regrowth, transport=transport
    )
    if saved is not None:
        commands = decode(
            saved["commands"], design, setting, tips=observer.offsets.shape[-2]
        )
    else:
        actions = []
    for t in range(design.steps):
        if saved is None:
            step = sim(state)
            act = step.records["bodies"].actions["intake"]
            if monitor is not None:
                monitor(state, step)
            actions.append(act)
            state = step.state
        else:
            step, act = None, commands[t]
        if active is not None:
            active.append(observer.active)
        frame = observer.step(act, step)
        if trace is not None:
            trace.append(frame)
    if saved is None:
        commands = torch.stack(actions)
    row = {"commands": encode(commands), "counts": torch.stack(observer.log).tolist()}
    if saved is not None and row != saved:
        raise ValueError("Archived actions fail to reproduce the physical balances")
    return row


def inspect(batches, setting, design):
    if len(batches) != design.batches:
        raise ValueError("Missing worlds")
    xy = torch.tensor([x["counts"] for x in batches], dtype=torch.double)
    if (
        xy.shape != (design.batches, design.steps, len(METRICS))
        or not xy.isfinite().all()
        or xy.min() < 0
    ):
        raise ValueError("Missing or invalid observations")
    live, attempts, food, damage, empty, wounds, both = xy.unbind(-1)
    n = design.worlds * SETTINGS[setting][-1]
    before = torch.cat((torch.full_like(live[:, :1], n), live[:, :-1]), 1)
    if (
        (live + empty + wounds + both != before).any()
        or (attempts > before).any()
        or (food > 5 * attempts + 1e-5).any()
        or (damage > food).any()
        or any(
            not torch.equal(x, x.round()) for x in (live, attempts, empty, wounds, both)
        )
    ):
        raise ValueError("Invalid stock, meals or deaths")
    count = n * design.batches
    rows = {
        "lifetime": live.sum() / count,
        "survivors": live[:, -1].sum() / count,
        "survival": live.sum(0) / count,
        "active": before.sum() / count,
        **{key: xy[..., i].sum() / count for i, key in enumerate(METRICS) if i},
    }
    for k in ("attempts", "food", "damage"):
        rows[k + "_rate"] = rows[k] / rows["active"]
    return {key: value.reshape(-1) for key, value in rows.items()}


def contrasts(rows):
    if set(rows) != {(k, a) for k in SETTINGS for a in ARMS}:
        raise ValueError("Need complete within-fit comparisons")
    out = {}
    for setting in SETTINGS:
        for metric in rows[setting, "immediate"]:
            values = {k: rows[setting, k][metric] for k in ARMS}
            for mode in ("immediate", "latent", "grounded"):
                values[mode + "-fixed"] = values[mode] - values[mode + "_fixed"]
            for name in (
                "unfelt",
                "latent",
                "grounded",
                "blocked",
                "neither",
                "scrambled",
            ):
                control = name if name in h.MODES else "immediate_" + name
                values["immediate-" + name] = values["immediate"] - values[control]
            for k, v in values.items():
                out[f"{setting}.{k}.{metric}"] = v
    for a, b in (
        ("stride", "anchor"),
        ("limited_stride", "limited_anchor"),
        ("limited_stride", "stride"),
        ("limited_anchor", "anchor"),
        ("shared", "limited_stride"),
    ):
        for mode in (
            "immediate",
            "unfelt",
            "immediate-fixed",
            "immediate-blocked",
            "immediate-scrambled",
        ):
            for metric in ("lifetime", "survivors", "food", "damage", "attempts"):
                k = f"{mode}.{metric}"
                out[f"{a}-{b}.{k}"] = out[a + "." + k] - out[b + "." + k]
    return out


def summarize(fits, *, repeats=32768):
    if set(fits) != set(SEEDS):
        raise ValueError("Use every training seed")
    keys = list(fits[SEEDS[0]])
    full = {k: torch.stack([fits[s][k] for s in SEEDS]) for k in keys}
    estimates = {}
    for i in range(0, len(keys), 64):
        summary = paired_curves(
            {k: full[k][1:] for k in keys[i : i + 64]}, seed=BOOT, repeats=repeats
        )
        estimates.update(summary.pop("estimates"))
    return {
        "seeds": list(SEEDS),
        "development": SEEDS[0],
        "fits": {k: x.tolist() for k, x in full.items()},
        "estimates": estimates,
        **summary,
    }


def metadata(root, seed, arm, design):
    mode = arm.split("_")[0]
    source = root / f"{mode}-{seed}.json.gz"
    return {
        "training": seed,
        "mode": mode,
        "arm": arm,
        "design": asdict(design),
        "source": hashlib.sha256(source.read_bytes()).hexdigest(),
        "meal": asdict(h.MEAL),
        "noise": 0.025,
        "reach": 1.2,
        "side": 8,
        "tips": 4,
        "types": 6,
        "features": 6,
        "metrics": list(METRICS),
        "settings": {k: list(v) for k, v in SETTINGS.items()},
    }


def trial(root, out, seed, arm, design, *, audit=False, resume=False, reproduce=False):
    cfg = metadata(root, seed, arm, design)
    path = out / f"{arm}-{seed}.json.gz"
    reuse = audit or reproduce or (resume and path.exists())
    model = h.read(root, cfg["mode"], seed)
    if reuse:
        saved = load(path)
        if saved["settings"] != cfg or set(saved["records"]) != set(SETTINGS):
            raise ValueError("Changed arm, settings, source or environment")
    rows = {}
    first = None
    summary = {}
    for name in SETTINGS:
        sim = engine(model, name, arm)
        if reuse:
            old = saved["records"][name]
            if len(old) != design.batches:
                raise ValueError("Incomplete records")
        rows[name] = [
            sample(
                sim,
                name,
                arm,
                design.first + i,
                design,
                saved=old[i] if reuse and not reproduce else None,
            )
            for i in range(design.batches)
        ]
        if reproduce and old != rows[name]:
            raise ValueError("Replay disagrees with saved trajectory")
        if name != "shared":
            commands = torch.cat(
                [decode(b["commands"], design, name)[0] for b in rows[name]]
            )
            if first is not None and not torch.equal(first, commands):
                raise ValueError("Body or depletion changed the first decision")
            first = commands
        summary[name, arm] = inspect(rows[name], name, design)
    if not reuse:
        save(path, {"settings": cfg, "records": rows})
    return summary


def study(
    out=OUT,
    *,
    root=ROOT,
    seeds=SEEDS,
    arms=ARMS,
    design=DEFAULT,
    audit=False,
    resume=False,
    reproduce=False,
    repeats=32768,
):
    if (
        not seeds
        or not arms
        or set(seeds) - set(SEEDS)
        or set(arms) - set(ARMS)
        or len(set(seeds)) != len(seeds)
        or len(set(arms)) != len(arms)
        or sum((audit, resume, reproduce)) > 1
    ):
        raise ValueError("Use different fits and at most one archive operation")
    fits = {}
    for seed in seeds:
        rows = {}
        for arm in arms:
            t = monotonic()
            rows.update(
                trial(
                    root,
                    out,
                    seed,
                    arm,
                    design,
                    audit=audit,
                    resume=resume,
                    reproduce=reproduce,
                )
            )
            print(
                seed,
                arm,
                *[f"{k}={float(rows[k, arm]['lifetime'][0]):.5f}" for k in SETTINGS],
                "seconds",
                round(monotonic() - t, 1),
                flush=True,
            )
        if set(arms) == set(ARMS):
            fits[seed] = contrasts(rows)
            print(seed, PRIMARY, float(fits[seed][PRIMARY][0]), flush=True)
    if set(fits) == set(SEEDS):
        path = out / "summary.json"
        result = summarize(fits, repeats=repeats)
        if audit or reproduce:
            if result != load(path):
                raise ValueError("Changed estimates")
        else:
            save(path, result)
    return fits


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--seeds", type=int, nargs="+", choices=SEEDS, default=SEEDS)
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=ARMS)
    parser.add_argument("--audit", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--reproduce", action="store_true")
    torch.set_num_threads(2)
    study(**vars(parser.parse_args()))
