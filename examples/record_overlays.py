"""An apparent traveling group made entirely of paths from separate worlds."""

import argparse
from pathlib import Path

import torch

from alife.analysis.neighbors import travel_windows
from alife.analysis.recording import Frame, comparison, rounded, save
from alife.experiments import neighbors as n
from alife.experiments import overlays as o

# Separate CPU example selected to illustrate a qualifying trio.
SEED = 172003
COUNT = 8
SCHEDULES = 32
GROUP = 1
ANCHOR = 6
STOP = 144
PROPERTIES = ("Speed", "Reserve", "Health", "Gain", "Injury", "In pair", "In trio")


@torch.inference_mode()
def record(brain, anchor):
    engine = o.build(brain, COUNT, False, anchor=anchor)
    state = engine.start(SCHEDULES * COUNT, seed=SEED)
    selected = slice(GROUP * COUNT, (GROUP + 1) * COUNT)
    slots = torch.arange(COUNT)
    log = []
    for tick in range(STOP + 1):
        pop = state.groups[n.GROUP]
        row = {k: v[selected, 0] for k, v in pop.body.items()}
        row["uid"] = torch.where(pop.alive[selected, 0], slots, -1)
        row["age"] = pop.age[selected, 0]
        log.append(row)
        if tick < STOP:
            state = engine(state).state

    def history(name):
        return torch.stack([r[name] for r in log])[:, None]

    pairs, trios = travel_windows(
        n.BASE.box,
        history("position")[:-1],
        history("velocity")[1:],
        history("uid")[:-1],
        history("age")[:-1],
        n.RULE,
    )
    frames = []
    for tick, row in enumerate(log):
        i = tick - n.RULE.window
        pair, trio = (
            x[i, 0].any(-1) if i >= 0 else torch.zeros(COUNT, dtype=torch.bool)
            for x in (pairs, trios)
        )
        vel = row["velocity"]
        speed = vel.norm(dim=-1)
        live = row["uid"] >= 0
        bodies = []
        for j in live.nonzero().flatten().tolist():
            x, y = row["position"][j]
            angle = torch.atan2(vel[j, 1], vel[j, 0])
            values = (
                x,
                y,
                n.BASE.radius,
                angle,
                speed[j],
                row["balance"][j],
                row["health"][j],
                *row["feedback"][j],
                pair[j],
                trio[j],
            )
            bodies.append([j, *map(rounded, values)])
        metrics = [int((live & (speed > 0)).sum()), int(pair.sum()), int(trio.sum())]
        frames.append(Frame(tick, metrics, bodies, []))
    return frames


def experiment():
    brain = n.r.read(n.ROOT, n.r.SEEDS[0], "visible")
    left = record(brain, None)
    right = record(brain, ANCHOR)
    for a, b in zip(left, right, strict=True):

        def body(frame):
            return next(x for x in frame.bodies if x[0] == ANCHOR)

        if body(a)[:-2] != body(b)[:-2]:
            raise ValueError("The chosen individual's physical history changed")
    if [x[0] for x in left[100].bodies if x[-1]] != [5, 6, 7] or right[100].metrics[-1]:
        raise ValueError("The illustrative event did not reproduce on this platform")
    result = comparison(
        "Apparent group travel in separate worlds",
        ("Common material schedule", left),
        ("Independent schedules", right),
        extent=n.BASE.box.lengths,
        periodic=True,
        metrics=("Moving", "In pairs", "In trios"),
        properties=PROPERTIES,
        note="Each body lives alone. The display overlays eight paths. Follow body 6 in both panels and watch bodies 5 and 7 from tick 88 to 100.",
    )
    result.update(
        focusBody=ANCHOR,
        startTick=100,
        restProperty=0,
        landmarks=[
            [0, "Start"],
            [88, "Watch 5, 6 and 7"],
            [100, "12 steps later"],
            [STOP, "End"],
        ],
        guide=[
            "At tick 100 the three paths on the left pass the joint travel test. None of the bodies could see, touch or compete with another body. Opposite edges meet.",
            "The worlds on the left receive matching proposals for drifting materials. Each body can use up its own stock. On the right each world receives a different schedule. The starting positions and motor draws stay the same.",
            "Body 6 keeps its original world in both panels. Every position, movement and physical consequence for that body is identical. Only the other paths can change its displayed membership in a pair or trio.",
            "In pairs and In trios count individuals in qualifying groups during the preceding 12 steps. All members must be adults and stay less than .65 apart, travel a net .39 units and agree in direction with cosine at least .8 for every pair.",
            "Arrows show the latest step. A circle indicates rest. Reserve, health, gains and injuries belong to the individual world. The group readings are computed after recording.",
            "This selected example changes the schedules before replay. The study instead regroups the same completed paths across schedules. This example contributes no data to those estimates.",
        ],
    )
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("runs/overlays.json"))
    torch.set_num_threads(2)
    save(p.parse_args().out, experiment())
