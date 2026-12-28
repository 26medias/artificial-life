"""Measure the effect of prior injury and current need on a moving body."""

from __future__ import annotations

from pathlib import Path

import torch

from alife.analysis import returning as probe
from alife.analysis import risk as archive
from alife.experiments import risk as r
from alife.experiments.archive import save as save
from alife.experiments.visual_trials import POLICIES as POLICIES
from alife.experiments.visual_trials import Design, VisualTrials
from alife.learning.risk import Course, batch
from alife.neural.risk import INTERVENTIONS

OUT = Path("runs/risk/evaluation")
RETURN = (*probe.RECALL, "no_motion")
NOVEL = ("intact",)
BOOT = 198201
MAIN = "buffered.familiar.intact.interaction"


TEST = Design()
DEVELOPMENT = Design(worlds=256, batches=1, offset=-10)


@torch.inference_mode()
def sample(model, scene, law, layout, seed, index):
    free = Course(scene, law, layout.device)
    arena = Course(probe.arena(scene), law, layout.device)
    data, draws = batch(scene, law, layout, seed, index)
    initial = free.begin(model, data)
    raw = {"free": {"starts": archive.encode(initial.body["reserves"].cpu())}}
    for condition in INTERVENTIONS:
        _, record = free.segment(
            model,
            initial,
            scene.steps,
            draws=draws,
            intervention=condition,
            diagnostics=True,
        )
        raw["free"][condition] = archive.pack(record)
    reference = None
    for label, ops in (("familiar", RETURN), ("novel", NOVEL)):
        raw[label] = {}
        for cue in ("injury", "harmless"):
            state, draws = probe.condition(
                arena,
                model,
                layout,
                seed,
                index,
                injured=cue == "injury",
                novel=label == "novel",
            )
            # Ensure only the prior contact, memories and hidden consequences differ.
            current = tuple(
                state.fields["surfaces." + k]
                for k in ("position", "material", "velocity", "active")
            ) + (draws,)
            if reference is None:
                reference = current
            elif any(
                not torch.equal(a, b) for a, b in zip(reference, current, strict=True)
            ):
                raise ValueError("The returning scene or the action draws changed")
            for need in probe.NEEDS:
                for condition in ops:
                    _, _, record = probe.return_trial(
                        arena, model, state, draws, need, condition
                    )
                    raw[label][f"{cue}.{need}.{condition}"] = archive.pack(record)
    return raw


def inspect(raw, mode, scene, law, worlds, seed=None, index=None):
    if set(raw) != {"free", "novel", "familiar"} or mode not in r.MODES:
        raise ValueError("Missing study components")
    unfelt = mode == "unfelt"
    free = archive.inspect_free(
        raw["free"], scene, law, worlds, INTERVENTIONS, unfelt=unfelt
    )
    out = {"free." + k: v for k, v in free.items()}
    for group, conditions in (("familiar", RETURN), ("novel", NOVEL)):
        measures = archive.inspect_return(
            raw[group],
            probe.arena(scene),
            law,
            worlds,
            novel=group == "novel",
            unfelt=unfelt,
            interventions=conditions,
        )
        out.update({group + "." + k: v for k, v in measures.items()})
    for group, conditions, fields in (
        ("free", INTERVENTIONS, ("lifetime", "survived", "injuries", "meals")),
        ("familiar", RETURN, ("interaction", "injury.change", "harmless.change")),
    ):
        for op in conditions:
            if op == "intact":
                continue
            for k in fields:
                out[f"{group}.intact-{op}.{k}"] = (
                    out[f"{group}.intact.{k}"] - out[f"{group}.{op}.{k}"]
                )
    for key in ("interaction", "injury.change", "harmless.change"):
        out["familiar-novel." + key] = (
            out["familiar.intact." + key] - out["novel.intact." + key]
        )
    return {k: x.sum().item() for k, x in out.items()}


def contrasts(group):
    if set(group) != set(r.MODES):
        raise ValueError("Use all controllers")
    out = {mode + "." + k: [v] for mode, row in group.items() for k, v in row.items()}
    for a, z in (
        ("buffered", "instant"),
        ("buffered", "unfelt"),
        ("instant", "unfelt"),
    ):
        for k in (
            "familiar.intact.interaction",
            "familiar.intact.injury.change",
            "familiar.intact.harmless.change",
            "familiar-novel.interaction",
            "free.intact.lifetime",
            "free.intact.survived",
            "free.intact.starved",
            "free.intact.injured",
            "free.intact-no_need.lifetime",
            "free.intact-no_recall.lifetime",
        ):
            out[f"{a}-{z}.{k}"] = [group[a][k] - group[z][k]]
    return out


EXPERIMENT = VisualTrials(
    OUT,
    TEST,
    BOOT,
    (
        "free.intact.lifetime",
        "free.intact-no_recall.lifetime",
        "familiar.intact.injury.change",
        "familiar.intact.harmless.change",
        "familiar.intact.interaction",
    ),
    sample,
    inspect,
    contrasts,
)
trial = EXPERIMENT.trial
study = EXPERIMENT.study


if __name__ == "__main__":
    parser = EXPERIMENT.parser(__doc__)
    development = parser.add_mutually_exclusive_group()
    development.add_argument("--pilot", action="store_true")
    development.add_argument("--repeat-pilot-scenes", action="store_true")
    torch.set_num_threads(2)
    args = vars(parser.parse_args())
    pilot = args.pop("pilot")
    if args.pop("repeat_pilot_scenes") or pilot:
        args.update(
            design=DEVELOPMENT,
            fit=r.PILOT if pilot else r.FIT,
            seeds=r.SEEDS[:1],
            modes=("buffered",),
        )
    study(**args)
