"""Trace how one report can change a later choice after an identical movement."""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

import torch

from alife.analysis.recording import comparison, observe, save
from alife.experiments import trial_choice as tc
from alife.experiments.archive import load
from alife.learning.segments import Segment, signature
from alife.learning.windows import DrawTable
from examples.record_contact import update_catalog
from examples.record_surface import OPTICS, measures

b = tc.e.b
ROOT = Path("results/transfer-choice")
FIT = tc.t.SEEDS[0]
NAME = "choice-report.json"


def display(state, step, shift, draw, meal, total):
    """Display the first world. Preserve the brain's actual measurements."""
    group = b.GROUP
    track = b.a.TRACK
    f = state.fields
    pop = state.groups[group]
    offset = shift * (track.side / b.a.GROUND.cells)
    position = (pop.body["position"] + offset) % track.side
    body = replace(pop, body={**pop.body, "position": position})
    view = replace(state, groups={group: body})
    r = step.records[group]
    readings = replace(r, signals={"votes": r.signals["motor.votes"]})
    memory = step.state.groups[group].memory
    signal = memory["choice.history"][:, 0, 0, -1, 1]
    volume = signal * (tc.COURSE.settings.duration * tc.COURSE.settings.unit)
    surface = f["surface"][:1].roll(tuple(shift.tolist()), (1, 2))
    disk = (f["surfaces.position"][0, 0] + offset) % track.side
    velocity = f["surfaces.velocity"][0, 0]
    chance = r.signals["probability"][0, 0, 0]
    return observe(
        view,
        group,
        0,
        (chance * 100, 1 - r.signals["index"][0, 0], volume[0], total),
        properties=(
            r.actions["turn"],
            draw * 100,
            torch.full_like(draw, track.reach),
            meal,
            *memory["choice.pool"].flatten(2).unbind(-1),
        ),
        markers=[(*disk, track.disk, torch.atan2(velocity[1], velocity[0]))],
        **measures(readings, surface, b.a.GROUND.span),
    )


@torch.inference_mode()
def record(root=ROOT):
    cfg = tc.COURSE
    d = cfg.settings.duration
    seed = FIT + 400
    bank = b.bank(b.a.SEEDS[0])
    rule = tc.t.read(root / "policies", FIT, "pool")
    raw = load(root / "trial" / f"trial-{FIT}.json.gz")["results"]

    def engine(disk, policy):
        return b.build(bank[None], b.a.TRACKS[disk], cfg=cfg.settings, selector=policy)

    smooth, rough = [engine(disk, rule) for disk in tc.e.TYPES[::-1]]
    start = smooth.start(cfg.worlds, seed=seed)
    table = DrawTable(
        d * (cfg.pre + cfg.post), start.device, seed, signature(smooth, start)
    )
    checkpoint, _ = Segment(smooth, tc.measure)(start, table, cfg.pre * d)
    # The substitute comes from imposing the same motor on a smooth copy.
    force = tc.Intervention(rule, force=True)
    first = engine("smooth", force)(checkpoint, stream=table.at(checkpoint.tick))
    end, _ = Segment(smooth, tc.measure)(first.state, table, d - 1)

    def pending(state):
        group = state.groups[b.GROUP]
        return group.memory["total"] + group.body["intake"]

    alternative = pending(end) / (d * cfg.settings.unit)
    shift = (
        (
            (b.a.TRACK.side / 2 - checkpoint.fields["surfaces.position"][0, 0])
            / (b.a.TRACK.side / b.a.GROUND.cells)
        )
        .round()
        .long()
    )
    forced = engine("rough", force)
    replace_meal = engine("rough", tc.Intervention(rule, reading=alternative))

    def take(key):
        state = checkpoint
        frames = []
        total = 0.0
        for tick in range(6 * d + 1):
            sim = (
                forced
                if tick == 0
                else replace_meal
                if tick == d and key == "substitute"
                else rough
            )
            step = sim(state, stream=table.at(state.tick))
            if tick % d == 0:
                draw = table.series[tc.e.DRAW][state.tick]
                meal = pending(state)
                h = torch.tensor(raw[key]["history"][tick // d])
                memory = step.state.groups[b.GROUP].memory
                p = step.records[b.GROUP].signals["probability"][:, 0, 0]
                if (
                    not torch.equal(h[:, 0], p)
                    or not torch.equal(h[:, 1], 1 - memory["index"][:, 0])
                    or not torch.equal(
                        h[:, 3], memory["choice.history"][:, 0, 0, -1, 1]
                    )
                ):
                    raise ValueError(
                        "The recording differs from the measured decisions"
                    )
                old = (
                    raw["past"]["history"][-1]
                    if tick == 0
                    else raw[key]["history"][tick // d - 1]
                )
                torch.testing.assert_close(
                    meal[:, 0], torch.tensor(old)[:, 2], rtol=2e-6, atol=1e-6
                )
            frames.append(display(state, step, shift, draw, meal, total))
            total += float(step.records[b.GROUP].events["received"][0, 0])
            state = step.state
        return frames

    a, bcopy = take("trial"), take("substitute")
    data = comparison(
        "A meal that changed a later movement",
        ("Actual meal", a),
        ("Substituted reading", bcopy),
        metrics=(
            "Rough chance (%)",
            "Rough motor",
            "Reported food",
            "Food since change",
        ),
        properties=(
            "Turn",
            "Shared draw (%)",
            "Optical range",
            "Actual meal",
            *(f"{k} pool {i}" for k in ("Rough", "Smooth") for i in range(1, 5)),
        ),
        optics=OPTICS,
        extent=b.a.TRACK.box.lengths,
        periodic=True,
        note="Both bodies use the same motor for the first 32 ticks shown. At tick 672 only the report of that meal differs. Watch the next two choices.",
    )
    data.update(
        startTick=672,
        focusBody=0,
        initialField=True,
        markerShape="disk",
        landmarks=[
            [640, "Imposed trial"],
            [672, "Change the report"],
            [704, "Different choices"],
            [736, "Next feedback"],
            [832, "Six bouts later"],
        ],
        guide=[
            "World zero of the first training pair. The two copies spent 640 ticks with a smooth disk. At tick 640 it starts exposing food and we impose the rough-trained motor for one bout.",
            "Every 32 ticks the body chooses a steering network. Rough motor is 1 if it uses the rough-trained network and 0 otherwise. After the imposed trial it uses that motor when Rough chance exceeds Shared draw.",
            "At tick 672 the actual meal matches. Only the right body gets a reading from a third copy where the disk remained smooth. The two chances differ but the draw selects the smooth-trained motor in both copies.",
            "At tick 704 the bodies are still together. The latest meals and both readings agree. The stored signals differ and now the same draw selects different motors. The map shows accessible ground. Both motors see only local measurements.",
        ],
    )
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("runs/choice-view"))
    args = parser.parse_args()
    torch.set_num_threads(2)
    result = record()
    save(args.out / NAME, result)
    update_catalog(
        args.out,
        [{"file": NAME, "title": result["name"], "group": "Individual learning"}],
        "choice-report",
    )
    for panel in result["panels"]:
        print(panel["title"])
        for tick, metrics, bodies, _ in panel["frames"][::32]:
            print(tick, metrics, bodies[0][6:9])
