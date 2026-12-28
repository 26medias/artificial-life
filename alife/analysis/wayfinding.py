"""Independent trajectory and reserve checks for contact in continuous fields."""

from __future__ import annotations

from dataclasses import replace

import torch

from alife.analysis import exploration as a
from alife.analysis import routes as r
from alife.analysis import sustenance as s
from alife.habitats import wayfinding as h
from alife.learning.branches import PairedSegment, stack_worlds
from alife.neural.exploration import ExploringRoutes

MOTION = ("steady", "disturbed")
ARMS = ("own", "shift", *a.FIXED, "translated", "translated_uniform")
GROUP = h.GROUP


def quantum(values):
    x = values.cpu() * h.SCALE
    if not torch.equal(x, x.long()):
        raise ValueError("Off-scale coordinate")
    return x.long()


def geometry(state):
    body = state.groups[GROUP].body
    return {
        "sources": quantum(state.fields["sources"]).tolist(),
        "start": quantum(body["position"][:, 0]).tolist(),
        "motors": quantum(body["motor_vectors"][:, 0]).tolist(),
    }


def position_digest(positions):
    """Use three little-endian bytes per component on either device."""
    if (positions < 0).any() or (positions >= 1 << 24).any():
        raise ValueError("Position out of range")
    return s.digest(torch.stack([(positions >> k) & 255 for k in (0, 8, 16)], -1))


def pack_disturbance(disturbance):
    shifted = disturbance + 32768
    if (shifted < 0).any() or (shifted >= 65536).any():
        raise ValueError("Execution noise out of range")
    return r.encode(torch.stack((shifted & 255, shifted >> 8), -1))


def unpack_disturbance(raw, terrain, design):
    shape = torch.Size((design.end, design.worlds, len(terrain.shape), 2))
    lo, hi = r.decode(raw, shape).unbind(-1)
    x = lo + 256 * hi - 32768
    limit = int(terrain.jitter * h.SCALE)
    if (x < -limit).any() or (x >= max(limit, 1)).any():
        raise ValueError("Execution noise out of range")
    return x


def measure(before, step):
    row = step.records[GROUP]
    base = a.decision_columns(row, row.events["absorbed"].sum(-1))
    body = step.state.groups[GROUP].body
    return torch.cat(
        (base, body["position"][:, 0], row.events["disturbance"][:, 0]), -1
    )


@torch.inference_mode()
def sample(
    model,
    mixture,
    regulator,
    terrain,
    seed,
    *,
    design=a.DESIGN,
    device="cpu",
    capture=0,
):
    def simulation(**options):
        brain = ExploringRoutes(model, terrain.actions, regulator, **options)
        return h.build(terrain, mixture, brain).to(device)

    w = design.worlds
    first = simulation().start(w, seed=seed)
    # Pair the geometry and body exactly. The switches live only in
    # the physical world and the trusted receptor.
    steady = replace(
        first,
        fields={
            **first.fields,
            "disturbed": torch.zeros_like(first.fields["disturbed"]),
        },
    )
    initial = stack_worlds([steady, first])
    records = {k: {} for k in MOTION}
    layout = geometry(first)
    d = len(terrain.shape)

    def record(arm, trace):
        for name, part in zip(MOTION, trace.cpu().split(w, dim=1), strict=True):
            row = a.pack(part)
            row["positions"] = position_digest(quantum(part[..., 10 : 10 + d]))
            noise = quantum(part[..., 10 + d :])
            if name == "steady":
                if noise.any():
                    raise ValueError("Unscheduled disturbance")
            else:
                gust = pack_disturbance(noise)
                if "disturbance" in layout and layout["disturbance"] != gust:
                    raise ValueError("Different disturbance schedule across conditions")
                layout["disturbance"] = gust
            records[name][arm] = row

    a.compare_schedules(
        initial, simulation, measure, record, design, capture, include_mask=False
    )
    alternate = replace(
        initial,
        fields={
            **initial.fields,
            "translated": torch.ones_like(initial.fields["translated"]),
        },
    )
    for arm, rate in (("translated", None), ("translated_uniform", 1.0)):
        sim = PairedSegment(
            simulation(fixed=rate),
            measure,
            worlds=w,
            block=design.block,
            capture=capture,
        )
        _, trace = sim(alternate, design.end)
        record(arm, trace)
    return {"layout": layout, "records": records}


def board(data, terrain, design):
    """Observer recovers fixed motor displacements, geometry and per-move noise."""
    w, d = design.worlds, len(terrain.shape)
    bounds = torch.tensor(terrain.shape) * h.SCALE

    def channel(key, shape):
        x = torch.tensor(data[key])
        if x.shape != shape or x.dtype != torch.long:
            raise ValueError("Expected a complete fixed-point world")
        return x

    start = channel("start", (w, d))
    sources = channel("sources", (w, 2, d))
    vectors = channel("motors", (w, terrain.actions, d))
    for p in (start, sources):
        if (p < 0).any() or (p >= bounds).any():
            raise ValueError("Position outside periodic box")
    shift = sources[:, 0] - sources[:, 1]
    diff = (shift + bounds // 2) % bounds - bounds // 2
    if (diff.square().sum(-1) < (2 * terrain.radius * h.SCALE) ** 2).any():
        raise ValueError("Nutrient sources must not overlap")
    axes = vectors.double() / h.SCALE
    # Each command has one reverse, one identical vector and d-1
    # perpendicular pairs. No assumption about how motors are numbered.
    products = (axes @ axes.transpose(-1, -2)).sort(-1).values
    expected = torch.zeros_like(products)
    expected[..., 0] = -(terrain.step**2)
    expected[..., -1] = terrain.step**2
    if not torch.allclose(products, expected, atol=4 / h.SCALE, rtol=0):
        raise ValueError("Invalid motor basis")
    return (
        bounds,
        start,
        sources,
        vectors,
        unpack_disturbance(data["disturbance"], terrain, design),
    )


def recover(raw, layout, terrain, design, disturbed):
    """Replay fixed-point movement and use closest approach to detect entries."""
    bounds, start, sources, vectors, noise = layout
    t, w = design.end, design.worlds
    motor = r.decode(raw["motor"], torch.Size((w, t))).T
    if (motor >= terrain.actions).any():
        raise ValueError("Unknown motor command")
    delta = vectors[torch.arange(w), motor]
    if disturbed:
        delta = delta + noise
    position = (start + delta.cumsum(0)) % bounds
    if position_digest(position) != raw["positions"]:
        raise ValueError("Trajectory mismatch")
    prev = torch.cat((start[None], position[:-1]))
    offset = prev.unsqueeze(-2) - sources
    offset = ((offset + bounds // 2) % bounds - bounds // 2).double()
    velocity = delta.unsqueeze(-2).double()
    fraction = -(velocity * offset).sum(-1) / velocity.square().sum(-1).clamp_min(1)
    closest = offset + fraction.clamp(0, 1).unsqueeze(-1) * velocity
    radius2 = (terrain.radius * h.SCALE) ** 2
    intake = (
        (offset.square().sum(-1) > radius2) & (closest.square().sum(-1) <= radius2)
    ).long()
    times = torch.arange(1, t + 1)[:, None, None]
    last = (times * intake).cummax(0).values
    stores = (s.LEVELS - (times - last)).clamp_min(0)
    effects = torch.cat((intake.sum(-1, keepdim=True), intake, stores), -1)
    if s.digest(effects) != raw["effects"]:
        raise ValueError("Crossing or intake mismatch")
    return motor, effects


def inspect(data, terrain, design=a.DESIGN):
    layout = board(data["layout"], terrain, design)
    records = data["records"]
    if set(records) != set(MOTION):
        raise ValueError("Missing movement law")
    groups = {}
    for name, arms in records.items():
        if set(arms) != set(ARMS):
            raise ValueError("Incomplete sensory comparison")
        stats, motor, mask, uniform = {}, {}, {}, {}
        for arm, raw in arms.items():
            commands, effects = recover(
                raw, layout, terrain, design, name == "disturbed"
            )
            without_path = {k: v for k, v in raw.items() if k != "positions"}
            report, motor[arm], mask[arm], uniform[arm] = a.decision_stats(
                without_path,
                commands,
                effects,
                terrain,
                design,
                has_rate=False,
                exclusive=False,
            )
            stats.update({arm + "." + k: v for k, v in report.items()})
        a.verify_draws(motor, mask, uniform)
        equal = all(
            arms["p32"][k] == arms["translated_uniform"][k]
            for k in ("motor", "effects", "positions")
        )
        if not equal or not uniform["translated_uniform"].all():
            raise ValueError("Translating the field changed uniform movement")
        groups[name] = stats
    return groups


def contrasts(rows):
    results = a.paired_settings(
        rows, h.SPACES, MOTION, ("translated", "shift", "p0", "p32")
    )
    for space in h.SPACES:
        for label in ("own", "own-translated", "p0", "p32"):
            key = label + ".late_reserve"
            results[space + ".disturbed-steady." + key] = (
                results[space + ".disturbed." + key] - results[space + ".steady." + key]
            )
    return results
