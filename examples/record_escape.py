"""Inspect a conditioned response and the cost of losing the first three images."""

import argparse
import math
from pathlib import Path

import torch

from alife.analysis.recording import Frame, comparison, receptor_ring, rounded, save
from alife.experiments import escape
from alife.experiments.evaluate_escape import CASES, Assay, Encounter
from alife.habitats.encounters import FieldOfView
from examples.record_contact import update_catalog

ROOT = Path("results/escape/policies")
SEED = 161173


@torch.inference_mode()
def record_path(model, probe, j, case, *, extent=2.8, history_map=None):
    """Return both outcomes on any matched single-surface path."""
    cfg = probe.cfg
    observer = FieldOfView(cfg)
    origin = probe.data.fields["plan.origin"][:, 0]
    elapsed = probe.conditioning + 8 + 3

    def xy(value):
        return cfg.box.displacement(value[:, 0] - origin) + extent / 2

    frames = [[], []]
    older = model.initial(probe.data.layout, {})["panoramas"]

    def capture(t, fields, body, obs, choice):
        nonlocal older
        view = observer.observe(fields, body)
        image = obs["spectrum"]
        clip = torch.cat([older, image.unsqueeze(-3)], -3)
        older = choice.memory["panoramas"]
        z = model.codec.encode(clip)
        logits, _ = model.codec.forecast(z)
        prob = logits.softmax(-1)[:, 0, 1:].unflatten(-1, (-1, cfg.rays)).sum(-2)
        pos = xy(body["position"])
        point = xy(fields["surfaces.position"])
        motion = fields["surfaces.velocity"][:, 0]
        brain = choice.signals
        attention = brain["attention"][:, 0]
        recall = brain["recall"][:, 0]
        signed = recall[..., 0] - recall[..., 1]
        active = 1 - brain["logits"][:, 0].softmax(-1)[:, 0]
        for i, timeline in zip((j, j + probe.worlds), frames, strict=True):
            speed = body["velocity"][i, 0]
            angle = math.atan2(speed[1], speed[0])
            markers = []
            if fields["surfaces.active"][i, 0]:
                markers = [
                    [
                        *map(rounded, point[i]),
                        cfg.disc,
                        rounded(math.atan2(motion[i, 1], motion[i, 0])),
                    ]
                ]
            rings = (
                receptor_ring("Recall", signed[i : i + 1], limits=(-1, 1)),
                receptor_ring("Attention", attention[i : i + 1], limits=(0, 1)),
                receptor_ring("Predicted touch", prob[i : i + 1], limits=(0, 1)),
                *(
                    receptor_ring(f"Band {k + 1}", image[i, :, :, k], limits=(-1, 1))
                    for k in range(cfg.channels)
                ),
                receptor_ring(
                    "Observer distance cue", view["proximity"][i], limits=(0, 1)
                ),
                receptor_ring("Observer visibility", view["present"][i], limits=(0, 1)),
            )
            record = [
                0,
                *map(
                    rounded,
                    [
                        *pos[i],
                        cfg.radius,
                        angle,
                        speed.norm(),
                        choice.actions["motor"][i, 0],
                        cfg.reach,
                        *brain["levels"][i, 0],
                        *brain["secretion"][i, 0],
                        body["feedback"][i, 0, 0] - body["feedback"][i, 0, 1],
                    ],
                ),
            ]
            metrics = [
                prob[i].sum(),
                (signed[i] * attention[i]).sum(),
                active[i] if t >= elapsed else 0,
                body["balance"][i, 0],
            ]
            timeline.append(
                Frame(t, list(map(rounded, metrics)), [record], markers, rings=rings)
            )

    history = probe.histories(model, (8,), capture=capture)[8]
    if history_map is not None:
        history = history_map(history)
    probe.run_path(
        model,
        history,
        case,
        capture=lambda t, *rest: capture(t + elapsed, *rest),
    )
    return frames


def compare_paths(title, left, right, *, note, elapsed, extent, selection):
    """Use the same inspector controls for every paired motion trial."""
    pair = comparison(
        title,
        left,
        right,
        periodic=False,
        extent=(extent, extent),
        metrics=("Touch forecast", "Recall", "Move chance", "Balance"),
        properties=(
            "Speed",
            "Motor",
            "Reach",
            *(f"Level {k + 1}" for k in range(4)),
            *(f"Drive {k + 1}" for k in range(4)),
            "Outcome",
        ),
        note=note,
        optics={"relative": False, "reach": 2, "proximity": 9, "present": 10},
    )
    pair.update(
        startTick=elapsed,
        focusBody=0,
        restProperty=0,
        landmarks=[
            [0, "First approach"],
            [6, "First outcome"],
            [14, "Preview"],
            [elapsed, "First free choice"],
            [22, "Response"],
        ],
        guide=[
            selection,
            "The body must rest until tick 17. Each diamond marks a moving surface. A contact removes it. The action draws, appearance and position at the first free choice match exactly. The arrow shows the body's previous motion.",
            "Bands 1 through 6 are the complete image at 64 bearings. Observer distance cue and visibility are drawn separately to show where the rays end. Both stay outside the policy.",
            "Touch forecast is the eye's predicted chance of skin contact within five ticks, learned at rest. Predicted touch shows the contribution of each bearing. The body can move and invalidate that forecast.",
            "Recall combines the evidence for gain minus injury at each ray using attention. Move chance is the probability of choosing any active movement. It is shown as zero during forced rest.",
            "Balance includes gains, injuries and effort through the previous tick. Outcome is the most recent feedback. The regulator supplies four drives to four decaying levels. Only the first two drives are trained to report recent gains and injuries.",
        ],
    )
    return pair


@torch.inference_mode()
def recordings(root=ROOT, *, fit=escape.SEEDS[0], seed=SEED):
    """Select the first example of an escape with an adverse sudden return."""
    model = escape.read(root, "history", fit)
    probe = Encounter(Assay(pairs=32, pair_seed=seed), "cpu")
    start = probe.histories(model, (8,))[8]
    a, b = [probe.run_path(model, start, CASES[k]) for k in ("approach", "sudden")]
    choices = (
        (a["time"][0] <= probe.horizon)
        & (a["time"][1] > probe.horizon)
        & (b["time"][1] <= probe.horizon)
    )
    if not choices.any():
        raise ValueError(
            "No example of an injury avoided with preview among these 32 pairs"
        )
    j = int(choices.nonzero()[0, 0])
    extent = 2.8
    elapsed = probe.conditioning + 8 + 3
    gain, harm = record_path(model, probe, j, CASES["approach"], extent=extent)
    _, sudden = record_path(model, probe, j, CASES["sudden"], extent=extent)

    def compare(preview):
        return compare_paths(
            "Three early images"
            if preview
            else "One injury changes the next encounter",
            ("Early view", harm) if preview else ("After gain", gain),
            ("Sudden return", sudden) if preview else ("After injury", harm),
            note=(
                "Both individuals were injured. Only the left eye sees the surface approaching before the first free choice."
                if preview
                else "The first contact has opposite effects. The same material approaches again from a new bearing at tick 14."
            ),
            extent=extent,
            elapsed=elapsed,
            selection=f"CPU example with fit {fit} and seed {seed}. Pair {j + 1} was the first of 32 with a helpful contact, an escape after injury and a second injury on sudden return. Use the full study for frequencies.",
        )

    return {"conditioning": compare(False), "preview": compare(True)}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("runs/escape-view"))
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--fit", type=int, default=escape.SEEDS[0])
    p.add_argument("--seed", type=int, default=SEED)
    args = p.parse_args()
    torch.set_num_threads(2)
    catalog = []
    for name, item in recordings(args.root, fit=args.fit, seed=args.seed).items():
        filename = f"escape-{name}.json"
        save(args.out / filename, item)
        catalog.append(
            {"file": filename, "title": item["name"], "group": "Individual learning"}
        )
        for panel in item["panels"]:
            print(panel["title"], panel["frames"][17][1], panel["frames"][-1][1])
    update_catalog(args.out, catalog, "escape-")
