"""Record the very same engine step, with one change, in three unlike organisms.

Run python -m examples.anatomy for a short comparison or add --out my-steps.json
to include the data used to draw the diagrams. These are observations of the
engine. No recorded picture, label or counterfactual is passed to a controller.
"""

import argparse
import inspect
import json
from pathlib import Path

import torch

from alife.core.trace import DEFAULT_FIELDS, EXTRA_FIELDS, Life, inspect_life
from alife.experiments import detours
from alife.experiments.archive import load
from alife.experiments.evaluate_detours import field
from alife.habitats import detour
from examples import body_plan, hopper

ROOT = Path(__file__).resolve().parents[1]
BROWSER = ROOT / "docs" / "anatomy.json"


def parts(engine, key):
    spec = engine.groups[key]

    def source(component):
        cls = type(component)
        return {
            "class": cls.__name__,
            "file": Path(inspect.getfile(cls)).resolve().relative_to(ROOT).as_posix(),
        }

    return {
        "sensor": source(spec.sensor),
        "controller": source(spec.controller),
        "body": source(spec.body),
        "habitat": source(engine.habitat),
    }


def record(engine, state, identity, *, following=None):
    """Keep pre-action state and this step's decisions separate from the next state."""
    step = engine.step(state)
    trace = inspect_life(identity, state, step, fields=DEFAULT_FIELDS + EXTRA_FIELDS)
    if trace is None or trace["died"]:
        raise ValueError(
            "The guide needs a step with a living participant on both sides"
        )
    # Sample the same individual on the next step to expose what carries over.
    next_engine = engine if following is None else following
    after = inspect_life(
        identity,
        step.state,
        next_engine.step(step.state),
        fields=("body", "memory", "observations"),
    )
    if after is None:
        raise ValueError("Lost the individual at the next observation")
    return {"before": trace, "after": after}


def pads():
    engine = hopper.build()
    state = engine.start(seed=1171)
    life = Life("population", 0, 0)
    first = record(engine, state, life)
    node = first["before"]["body"]["node"]
    sites = state.fields["links"][0, node].tolist()
    second = state.clone()
    second.fields["stock"][0, first["after"]["body"]["node"]] = 0
    return {
        "parts": parts(engine, life.group),
        "sites": sites,
        "original": first,
        "changed": record(engine, second, life),
    }


def wood():
    seed = 350102
    world = {key: x[18:19] for key, x in field("pocket").items()}
    weights = load(detours.path(detours.ROOT, seed, "mixed"))["weights"]
    brain = torch.tensor(weights, dtype=torch.float64)
    engine = detour.build(world, brain, 120).double()
    muted = detour.build(world, brain, 120, mode="no_touch").double()
    state = engine.start()
    for _ in range(8):
        state = engine.step(state).state
    life = Life("walker", 0, 0)
    normal = record(engine, state, life)
    # Only the chosen observation is muted. Restore touch on the next step.
    other = record(muted, state, life, following=engine)
    return {
        "parts": parts(engine, life.group),
        "world": {k: v[0].tolist() for k, v in world.items()},
        "turn": detour.DEFAULT.turn,
        "pace": detour.DEFAULT.pace,
        "original": normal,
        "changed": other,
    }


def shore():
    model = body_plan.roaming.h.read(body_plan.roaming.ROOT, "immediate", body_plan.FIT)
    rooted = body_plan.assemble(body_plan.BodyPlan(), model)
    walker = body_plan.assemble(body_plan.BodyPlan(walk=True), model)
    state = rooted.start(body_plan.BATCH, seed=body_plan.SEED)
    life = Life("bodies", 0, 0)
    return {
        "parts": parts(rooted, life.group),
        "original": record(rooted, state, life),
        "changed": record(walker, state, life),
    }


@torch.inference_mode()
def capture():
    return {"hopper": pads(), "beetle": wood(), "feeder": shore()}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path)
    p.add_argument(
        "--check", action="store_true", help="Compare with the published diagrams"
    )
    a = p.parse_args()
    torch.set_num_threads(1)
    cases = capture()
    for name, trial in cases.items():
        print(name, "→", " → ".join(v["class"] for v in trial["parts"].values()))
        for branch in ("original", "changed"):
            row = trial[branch]["before"]
            print(" ", branch, "actions", row["actions"], "intents", row["intents"])
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(
            json.dumps(cases, allow_nan=False, separators=(",", ":")) + "\n"
        )
    if a.check and json.loads(BROWSER.read_text()) != cases:
        raise ValueError("Published step measurements differ from the fresh engine run")


if __name__ == "__main__":
    main()
