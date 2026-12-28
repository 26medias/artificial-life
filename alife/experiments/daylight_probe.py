"""Measure sensory recognition and recall separately after one day in a community."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from time import monotonic

import torch
import torch.nn.functional as F

from alife.analysis.estimates import paired_curves
from alife.experiments import daylight as d
from alife.experiments.archive import load, save
from alife.habitats.optics import Scene
from alife.habitats.trails import scent
from alife.spatial import entry_time

SEED = 173201
BOOT = 173251
ARMS = ("own", "zero", "scrambled", "query", "records", "both")
METRICS = (
    "identity",
    "accuracy",
    "evidence",
    "strength",
    "gain",
    "harm",
    "effort",
    "net",
)
TRIAL = d.comparisons()["learn"]
CHEM = replace(d.CHEMISTRY, releases=TRIAL.releases)
CFG = d.c.BASE


@dataclass(frozen=True)
class Probe:
    distance: float = 0.29
    speed: float = 0.12

    def __post_init__(self):
        if (
            not 0 < self.speed < CFG.side / 2
            or not CFG.radius + CFG.disc < self.distance < CFG.side / 2
        ):
            raise ValueError("Use a separate source traveling toward the body")


TEST = Probe()


def hits(directions, test=TEST):
    """Each command's one-step contact with the same source, before sampling."""
    position = directions.new_tensor([test.distance, 0])
    velocity = directions.new_tensor([-test.speed, 0])
    return entry_time(
        CFG.box,
        position,
        velocity - CFG.thrust * directions,
        directions.new_tensor(CFG.radius + CFG.disc),
    ).isfinite()


def odor(texture, order, test=TEST):
    """Four clean frames with a single source and the body's actual wiring."""
    n = len(texture)
    raw = texture[:, None]
    scene = Scene(
        texture.new_tensor([test.distance, 0]).expand(n, 1, 2),
        texture.new_tensor([-test.speed, 0]).expand(n, 1, 2),
        texture.new_full((n, 1), CFG.disc),
        raw,
        raw,
        torch.ones(n, 1, dtype=torch.bool, device=texture.device),
    )
    frame = scent(CHEM, scene)
    batch = (n, order.shape[1], *frame.shape[1:])
    return (
        frame.unsqueeze(1)
        .expand(batch)
        .gather(-1, order[:, :, None, None, :].expand(batch))
    )


def ideal_records(model, pop, textures, sign):
    """A privileged control in a disposable copy of an individual."""
    layout = pop.layout(textures.dtype)
    records = model.store.initial(layout)
    if textures.shape[1] > model.spec.memories:
        raise ValueError("Need room for every reference material")
    for j in range(textures.shape[1]):
        key = F.pad(textures[:, j], (0, model.link.source))
        records = model.store.write(
            records,
            key[:, None].expand(-1, layout.slots, -1),
            sign[:, j, None, None].expand(-1, layout.slots, 1),
            pop.alive,
        )
    # The real feedback still enters the regulator and the motor.
    return {**records, "measured": torch.zeros_like(pop.alive)}


def recognition(prediction, textures, index):
    """Score the true visual texture with fractional credit for exact ties."""
    scores = prediction @ textures.transpose(-1, -2)
    winners = scores == scores.amax(-1, keepdim=True)
    return winners[..., index].float() / winners.sum(-1)


def alternatives(model, pop, frame, texture, known):
    body = pop.body
    obs = {
        "odor": frame[:, :, -1],
        **{k: body[k] for k in ("feedback", "velocity", "fatigue")},
    }
    own = {**pop.memory, "recent_odor": frame[:, :, :-1].mean(-2)}
    source = model.summaries(obs, own)[1]["odor"]
    # Replacing the matrix by this outer product makes this one odor
    # retrieve the exact unit texture. No second query sees that matrix.
    ideal = source[..., None] * texture[:, None, None, :]
    w = own["association"]
    for arm in ARMS:
        state = own
        if arm in ("records", "both"):
            state = {**own, **known}
        if arm in ("both", "query"):
            state = {**state, "association": ideal}
        if arm == "zero":
            state = {**state, "association": torch.zeros_like(w)}
        if arm == "scrambled":
            state = {**state, "association": w.roll(1, -1)}
        yield arm, obs, state, model.link(state["association"], source)


@torch.inference_mode()
def probe(engine, state, test=TEST):
    pop = state.groups[d.GROUP]
    group = engine.groups[d.GROUP]
    model = group.controller.first
    labels = state.fields["spectra"]
    sign = 2 * state.fields["effects"].float() - 1
    known = ideal_records(model, pop, labels, sign)
    touch = hits(group.body.directions, test).float()
    if touch[0] != 1 or touch.all() or sign.sum(-1).ne(0).any():
        raise ValueError("Use balanced signs and an avoidable contact")
    values = {arm: [] for arm in ARMS}
    for j in range(labels.shape[1]):
        texture = labels[:, j]
        effect = sign[:, j, None]
        frame = odor(texture, pop.body["wiring"], test)
        for arm, obs, memory, predicted in alternatives(
            model, pop, frame, texture, known
        ):
            decision = model.step(obs, memory, {})
            p = decision.signals["logits"].softmax(-1)
            hit = p @ touch
            effort = 1 - p[..., 0]
            recall, strength = decision.signals["recall"].unbind(-1)
            signed = effect * recall
            y = torch.stack(
                (
                    recognition(predicted, labels, j),
                    0.5 * (1 + signed.sign()),
                    signed,
                    strength,
                    hit * (effect > 0) * 2,
                    hit * (effect < 0) * 2,
                    effort,
                    hit * effect - CFG.cost * effort,
                ),
                -1,
            )
            values[arm].append(y)
    metrics = torch.stack([torch.stack(v).mean(0) for v in values.values()])
    return {
        "living": pop.size.tolist(),
        "measured": (pop.alive & pop.memory["association"].ne(0).any((-1, -2)))
        .sum(1)
        .tolist(),
        "sums": (metrics * pop.alive[None, :, :, None])
        .sum(2, dtype=torch.float64)
        .tolist(),
    }


@torch.inference_mode()
def measure(models, seed, worlds):
    device = models["learn"].motors.device
    engine = d.build(models, TRIAL).to(device)
    state = engine.start(worlds, seed=seed)
    for _ in range(d.LIGHT.day):
        state = engine(state).state
    return probe(engine, state)


def inspect(row, worlds):
    count = torch.as_tensor(row["living"], dtype=torch.float64)
    measured = torch.as_tensor(row["measured"], dtype=torch.float64)
    sums = torch.as_tensor(row["sums"], dtype=torch.float64)
    if (
        count.shape != (worlds,)
        or measured.shape != count.shape
        or sums.shape != (len(ARMS), worlds, len(METRICS))
        or not all(x.isfinite().all() for x in (count, measured, sums))
        or (count > d.DEFAULT.population.capacity).any()
        or count.sum() <= 0
        or (measured < 0).any()
        or (measured > count).any()
        or not torch.equal(count, count.round())
        or not torch.equal(measured, measured.round())
    ):
        raise ValueError("Invalid population or probe layout")
    v = dict(zip(METRICS, sums.unbind(-1), strict=True))
    zero = ARMS.index("zero")
    if (
        (sums.abs() > count[None, :, None] + 1e-5).any()
        or any(
            (v[k] < 0).any()
            for k in ("identity", "accuracy", "strength", "gain", "harm", "effort")
        )
        or not torch.equal(v["identity"][zero], count / 4)
        or not torch.equal(v["accuracy"][zero], count / 2)
        or not torch.equal(
            v["identity"][ARMS.index("own")], v["identity"][ARMS.index("records")]
        )
        or any(
            not torch.equal(v["identity"][ARMS.index(k)], count)
            for k in ("query", "both")
        )
        or not torch.allclose(
            v["net"],
            0.5 * (v["gain"] - v["harm"]) - CFG.cost * v["effort"],
            atol=2e-6,
            rtol=0,
        )
    ):
        raise ValueError("Invalid ideal or negative control, probabilities or budget")
    means = sums.sum(1) / count.sum()
    return {
        "living": int(count.sum()),
        "acquired": int(measured.sum()),
        "metrics": {
            a: dict(zip(METRICS, x.tolist(), strict=True))
            for a, x in zip(ARMS, means, strict=True)
        },
    }


def summarize(fits, *, repeats=32768):
    if set(fits) != set(d.SEEDS):
        raise ValueError("Use all starting actors")
    arms = {
        k: torch.tensor(
            [[fits[s]["metrics"][k][m] for m in METRICS] for s in d.SEEDS[1:]],
            dtype=torch.float64,
        )
        for k in ARMS
    }
    changes = {k + "-own": arms[k] - arms["own"] for k in ARMS[1:]}
    return {
        "starts": list(d.SEEDS),
        "columns": list(METRICS),
        "fits": {str(k): v for k, v in fits.items()},
        "intervals": paired_curves({**arms, **changes}, seed=BOOT, repeats=repeats),
    }


def study(
    out,
    device="cpu",
    *,
    root=d.t.ROOT,
    seeds=d.SEEDS,
    resume=False,
    audit=False,
    reproduce=False,
):
    if not seeds or len(set(seeds)) != len(seeds) or set(seeds) - set(d.SEEDS):
        raise ValueError("Use distinct fitted motors")
    fits = {}
    design = replace(d.DEFAULT, seed=SEED, schedule=(d.LIGHT.day,))
    for seed in seeds:
        start = monotonic()
        models = d.actors(d.t.n.read(root, seed, device="cpu" if audit else device))
        meta = d.settings(seed, root, TRIAL, design)
        for key in ("counts", "phases", "probes"):
            del meta[key]
        meta.update(probe=asdict(TEST), arms=list(ARMS), metrics=list(METRICS))
        path = out / f"probe-{seed}.json.gz"
        reuse = audit or reproduce or (resume and path.exists())
        if reuse:
            data = load(path)
            if data["settings"] != meta:
                raise ValueError("Changed probe configuration")
        if not reuse or reproduce:
            row = measure(models, meta["world_seed"], design.worlds)
            if reproduce and data["results"] != row:
                raise ValueError("Replay differs")
            data = {
                "settings": meta,
                "torch": str(torch.__version__),
                "device": str(device),
                "results": row,
            }
        fits[seed] = inspect(data["results"], design.worlds)
        if not reuse:
            save(path, data)
        stats = fits[seed]["metrics"]
        print(
            seed,
            *(f"{a}={stats[a]['accuracy']:.4f}" for a in ARMS),
            "seconds",
            round(monotonic() - start, 1),
            flush=True,
        )
    if tuple(seeds) == d.SEEDS:
        report = summarize(fits)
        path = out / "summary.json"
        if audit or reproduce:
            if load(path) != report:
                raise ValueError("Stored summary differs")
        else:
            save(path, report)
    return fits


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=d.t.ROOT)
    p.add_argument("--seeds", nargs="+", type=int, default=d.SEEDS)
    p.add_argument("--out", type=Path, default=Path("runs/daylight/probe"))
    p.add_argument("--device", default="cpu")
    mode = p.add_mutually_exclusive_group()
    for option in ("audit", "resume", "reproduce"):
        mode.add_argument("--" + option, action="store_true")
    torch.set_num_threads(2)
    study(**vars(p.parse_args()))
