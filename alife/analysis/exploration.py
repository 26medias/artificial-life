"""Compare the timing of uniform motor draws under the same physical conditions."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from alife.analysis import forecast_choice as f
from alife.analysis import routes as r
from alife.analysis import sustenance as s
from alife.habitats import routes as h
from alife.learning.branches import PairedSegment, stack_worlds
from alife.learning.exploration import MAINTENANCE
from alife.neural.exploration import ExploringRoutes

FIXED = {f"p{i}": i / 32 for i in (0, 1, 2, 4, 8, 16, 32)}
ARMS = ("own", "shift", "masked", *FIXED)
GROUP = h.GROUP


@dataclass(frozen=True)
class Design:
    worlds: int = 96
    period: int = 96
    block: int = 32

    def __post_init__(self):
        if (
            any(
                type(k) is not int or k < 1
                for k in (self.worlds, self.period, self.block)
            )
            or self.worlds < 2
            or self.period % self.block
        ):
            raise ValueError("Use at least two worlds and whole time blocks")

    @property
    def end(self):
        return 8 * self.period


DESIGN = Design()


def measure(before, step):
    row = step.records[GROUP]
    return decision_columns(row, row.events["arrival"])


def decision_columns(row, marker):
    q = row.signals["scores"]
    best = q == q.amax(-1, keepdim=True)
    bits = 1 << torch.arange(q.shape[-1], device=q.device)
    mask = (best.long() * bits).sum(-1)
    levels = row.events["stores"]
    return torch.stack(
        (
            row.actions["motor"],
            marker,
            *row.events["absorbed"].unbind(-1),
            *(s.LEVELS * levels).unbind(-1),
            mask,
            row.signals["uniform"],
            row.signals["departure"],
            row.signals["rate"],
        ),
        -1,
    ).squeeze(1)


def pack(data):
    """Observer records highest-scoring commands independently of the override."""
    data = data.cpu()
    choice = data[..., 0].long()
    mask = data[..., 6].long()
    used = data[..., 7].bool()
    if not ((mask & (1 << choice)) == 0).equal(data[..., 8].bool()):
        raise ValueError("Movement outside the maximizing set is mislabeled")
    return {
        "motor": r.encode(choice.T),
        "effects": s.digest(data[..., 1:6]),
        "mask_and_draw": r.encode((mask * 2 + used).T),
    }


def replay_draws(timing):
    """Intervene only on the draw used for the choice of motor distribution.

    Both copies use a threshold of 0.5. Send the original binary schedule
    to one copy and a different world's schedule to the other. No controller
    receives a second observation or any knowledge of the donor.
    """
    worlds = timing.shape[-1]
    paired = torch.cat((timing, timing.roll(1, dims=-1)), dim=1).flatten(1)

    def apply(tick, draws):
        candidates = [k for k in draws.series if k[0][-1:] == ("explore",)]
        if len(candidates) != 1:
            raise ValueError("Expected a single exploration draw")
        target = draws.series[candidates[0]]
        values = paired[tick : tick + draws.steps]
        if worlds < 2 or target.shape != (*values.shape, 1):
            raise ValueError("Expected two copies of the complete override stream")
        target.copy_(torch.where(values.unsqueeze(-1), 0.25, 0.75))

    return apply


@torch.inference_mode()
def sample(
    model, mixture, regulator, space, seed, *, design=DESIGN, device="cpu", capture=0
):
    w = design.worlds
    if space.actions > 7:
        raise ValueError("Archive uses seven bits for the command set")

    def simulation(textures=None, **options):
        brain = ExploringRoutes(model, space.actions, regulator, **options)
        return h.build(
            space, mixture, brain, textures=textures, maintenance=MAINTENANCE
        ).to(device)

    layout = None
    starts = []
    for count in f.TEXTURES.values():
        first = simulation(count).start(w, seed=seed)
        view = r.layout_record(first, space)
        if layout is not None and layout != view:
            raise ValueError("Changed geometry, starting site or movement wiring")
        layout = view
        starts.append(first)
    initial = stack_worlds(starts)
    records = {name: {} for name in f.TEXTURES}

    def record(arm, trace):
        for name, x in zip(records, trace.split(w, dim=1), strict=True):
            records[name][arm] = pack(x)
            if arm in ("own", "masked"):
                # Quantization here is for inspection only. Actions and flags
                # are recorded exactly and use full precision in the engine.
                records[name][arm]["rate"] = r.encode((255 * x[..., 9]).round().T.cpu())

    compare_schedules(initial, simulation, measure, record, design, capture)
    return {"layout": layout, "records": records}


def compare_schedules(
    initial, simulation, measure, record, design, capture, *, include_mask=True
):
    """Run observed, exact replay, reassigned and fixed override schedules."""
    n, w = initial.worlds, design.worlds

    def run(state, *, intervene=None, **options):
        sim = PairedSegment(
            simulation(**options),
            measure,
            worlds=w,
            block=design.block,
            capture=capture,
        )
        return sim(state, design.end, intervene=intervene)[1]

    own = run(initial)
    record("own", own)
    timing = own[..., 7].bool().unflatten(1, (n // w, w))
    schedule = run(
        stack_worlds([initial, initial]), fixed=0.5, intervene=replay_draws(timing)
    )
    same, shift = schedule.split(n, dim=1)
    if not same[..., :9].equal(own[..., :9]):
        raise ValueError("Replaying own schedule changed choices or consequences")
    record("shift", shift)
    if include_mask:
        record("masked", run(initial, mask_stores=True))
    rates = torch.tensor(list(FIXED.values())).repeat_interleave(n).view(-1, 1)
    constant = run(stack_worlds([initial] * len(FIXED)), fixed=rates)
    for arm, part in zip(FIXED, constant.split(n, dim=1), strict=True):
        record(arm, part)


def summarize(raw, layout, space, design, arm):
    start, targets, graph = layout
    n, length = design.worlds, design.end
    full = torch.full((n, 2), s.LEVELS, dtype=torch.long)
    motor, effects = s.recover(raw, start, graph, targets, full, length, design)
    return decision_stats(
        raw, motor, effects, space, design, has_rate=arm in ("own", "masked")
    )


def decision_stats(raw, motor, effects, space, design, *, has_rate, exclusive=True):
    """Recover realized decisions after an independent replay of the habitat."""
    fields = {"motor", "effects", "mask_and_draw"}
    if raw.keys() != fields | ({"rate"} if has_rate else set()):
        raise ValueError("Incomplete movement or exploration record")
    shape = torch.Size((design.worlds, design.end))
    coded = r.decode(raw["mask_and_draw"], shape).T
    mask, uniform = coded >> 1, (coded % 2).bool()
    departure = (mask & (1 << motor)) == 0
    if (
        (mask == 0).any()
        or (mask >= 2**space.actions).any()
        or (departure & ~uniform).any()
        or not mask[0].eq(2**space.actions - 1).all()
    ):
        raise ValueError("Invalid command set or departure without a uniform draw")

    def blocks(x):
        return x.double().reshape(8, -1).mean(-1)

    row = s.metrics(effects, design, None)
    row["uniform"] = blocks(uniform)
    row["departure"] = blocks(departure)
    intake = effects[..., 1:3]
    row["found"] = s.acquisition(intake, design.period, exclusive=exclusive)["both"]
    if has_rate:
        rate = r.decode(raw["rate"], shape).T.double() / 255
        row["rate"] = blocks(rate)
        # Classification belongs to the observer. Stratify by what the body
        # has encountered before selecting an action, never by future success.
        count = (intake.cumsum(0) - intake).gt(0).sum(-1)
        for i in range(3):
            row[f"before{i}"] = blocks(count == i)
            row[f"draw{i}"] = blocks(uniform & (count == i))
    return row, motor, mask, uniform


def inspect(data, space, design=DESIGN):
    layout = r.board(data["layout"], space, design.worlds)
    records = data["records"]
    if set(records) != set(f.TEXTURES):
        raise ValueError("Missing texture comparison")
    comparisons = {}
    for name, arms in records.items():
        if set(arms) != set(ARMS):
            raise ValueError("Missing intervention on exploration")
        rows, motor, mask, uniform = {}, {}, {}, {}
        for arm in ARMS:
            report, motor[arm], mask[arm], uniform[arm] = summarize(
                arms[arm], layout, space, design, arm
            )
            rows.update({arm + "." + k: v for k, v in report.items()})
        verify_draws(motor, mask, uniform)
        comparisons[name] = rows
    return comparisons


def verify_draws(motor, mask, uniform):
    if not uniform["shift"].equal(uniform["own"].roll(1, dims=1)):
        raise ValueError("Reassigned schedule differs from the paired draw record")
    if uniform["p0"].any() or not uniform["p32"].all():
        raise ValueError("Incorrect fixed extreme")
    ordered = list(FIXED)
    for a, b in zip(ordered[:-1], ordered[1:], strict=True):
        if (uniform[a] & ~uniform[b]).any():
            raise ValueError("Fixed schedules violate common draw order")
    # A uniform command must be identical across arms. So must the
    # best command when the overall draw maximum is in the tied set.
    for key in motor:
        winner = motor["p32"]
        required = uniform[key] | ((mask[key] & (1 << winner)) != 0)
        if (required & (motor[key] != winner)).any():
            raise ValueError("Movement changed under a shared motor draw")


def contrasts(records):
    return paired_settings(
        records, h.SPACES, f.TEXTURES, ("shift", "masked", "p0", "p32")
    )


def paired_settings(records, bodies, conditions, alternatives):
    """Take equal means over the two crossed factors before choosing a fixed rate."""
    groups = dict(records)
    groups["all"] = f.average(list(records.values()))
    for name in bodies:
        groups[name] = f.average([records[name + "." + t] for t in conditions])
    for t in conditions:
        groups[t] = f.average([records[name + "." + t] for name in bodies])
    results = {}
    for name, row in groups.items():
        out = dict(row)
        for alt in alternatives:
            for k in ("reserve", "found", "late_reserve", "late_supplied", "departure"):
                out[f"own-{alt}.{k}"] = row["own." + k] - row[alt + "." + k]
        values = torch.stack([row[k + ".late_reserve"] for k in FIXED])
        out["best.late_reserve"] = values.amax(0)
        out["own-best.late_reserve"] = (
            row["own.late_reserve"] - out["best.late_reserve"]
        )
        results.update({name + "." + k: v for k, v in out.items()})
    return results
