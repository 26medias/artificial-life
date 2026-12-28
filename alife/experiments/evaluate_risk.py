"""Measure the effect of prior injury and current need on a moving body."""

from __future__ import annotations

import argparse
import hashlib
from dataclasses import asdict, dataclass
from pathlib import Path
from time import monotonic

import torch

from alife.analysis import returning as probe
from alife.analysis import risk as archive
from alife.analysis.estimates import paired_blocks
from alife.core import Layout
from alife.experiments import risk as r
from alife.experiments.archive import load, save
from alife.learning.risk import Course, batch
from alife.neural.risk import INTERVENTIONS

POLICIES = Path("results/risk/policies")
OUT = Path("runs/risk/evaluation")
RETURN = (*probe.RECALL, "no_motion")
NOVEL = ("intact",)
BOOT = 198201
MAIN = "buffered.familiar.intact.interaction"


@dataclass(frozen=True)
class Design:
    worlds: int = 128
    batches: int = 8
    offset: int = 1000

    def __post_init__(self):
        if (
            any(type(x) is not int or x < 1 for x in (self.worlds, self.batches))
            or type(self.offset) is not int
        ):
            raise ValueError("Use a positive population and batch count")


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


def inspect(raw, mode, scene, law, worlds):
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


def trial(
    out,
    seed,
    mode,
    *,
    policies=POLICIES,
    root=r.ROOT,
    design=TEST,
    scene=r.SCENE,
    law=r.LAW,
    fit=r.FIT,
    device="cpu",
    resume=False,
    reproduce=False,
    audit=False,
):
    if (
        mode not in r.MODES
        or seed not in r.SEEDS
        or sum((resume, reproduce, audit)) > 1
    ):
        raise ValueError("Use a known controller and one archive operation")
    source = policies / f"{mode}-{seed}.json.gz"
    path = out / source.name
    cfg = {
        "mode": mode,
        "seed": seed,
        "design": asdict(design),
        "scene": asdict(scene),
        "law": asdict(law),
        "source": hashlib.sha256(source.read_bytes()).hexdigest(),
    }
    policy = r.read(policies, mode, seed, root=root, cfg=scene, law=law, fit=fit)
    reuse = audit or reproduce or (resume and path.exists())
    if reuse:
        saved = load(path)
        if saved["settings"] != cfg or len(saved["records"]) != design.batches:
            raise ValueError("Missing trials or changed controller, seed or scene")
    if not reuse or reproduce:
        policy.to(device)
        layout = Layout(design.worlds, 1, torch.device(device))
    rows = []
    totals = {}
    for i in range(design.batches):
        if reuse and not reproduce:
            raw = saved["records"][i]
        else:
            raw = sample(policy, scene, law, layout, seed + design.offset, i)
            if reproduce and raw != saved["records"][i]:
                raise ValueError(
                    "Visual actions, contacts or measured survival changed"
                )
        metrics = inspect(raw, mode, scene, law, design.worlds)
        for k, value in metrics.items():
            totals[k] = totals.get(k, 0) + value
        rows.append(raw)
    means = {k: value / (design.worlds * design.batches) for k, value in totals.items()}
    if reuse and saved["means"] != means:
        raise ValueError("Inconsistent reported outcomes")
    if not reuse:
        save(
            path,
            {
                "settings": cfg,
                "records": rows,
                "means": means,
                "device": str(device),
                "torch": str(torch.__version__),
            },
        )
    return means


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


def study(out=OUT, *, seeds=r.SEEDS, modes=r.MODES, repeats=32768, **options):
    if any(
        not used or len(set(used)) != len(used) or set(used) - set(known)
        for used, known in ((seeds, r.SEEDS), (modes, r.MODES))
    ):
        raise ValueError("Use distinct known policies")
    fits = {}
    for seed in seeds:
        group = {}
        for mode in modes:
            start = monotonic()
            row = trial(out, seed, mode, **options)
            group[mode] = row
            print(
                seed,
                mode,
                *(
                    f"{k}={row[k]:.5f}"
                    for k in (
                        "free.intact.lifetime",
                        "free.intact-no_recall.lifetime",
                        "familiar.intact.injury.change",
                        "familiar.intact.harmless.change",
                        "familiar.intact.interaction",
                    )
                ),
                "seconds",
                round(monotonic() - start, 2),
                flush=True,
            )
        if set(modes) == set(r.MODES):
            fits[seed] = contrasts(group)
    if set(fits) == set(r.SEEDS):
        summary = paired_blocks(
            fits, r.SEEDS, development=1, seed=BOOT, repeats=repeats
        )
        path = out / "summary.json"
        if options.get("audit") or options.get("reproduce"):
            if load(path) != summary:
                raise ValueError("Estimated effects changed")
        else:
            save(path, summary)
    return fits


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--policies", type=Path, default=POLICIES)
    parser.add_argument("--root", type=Path, default=r.ROOT)
    parser.add_argument("--modes", nargs="+", choices=r.MODES, default=r.MODES)
    parser.add_argument(
        "--seeds", nargs="+", type=int, choices=r.SEEDS, default=r.SEEDS
    )
    parser.add_argument("--device", default="cpu")
    development = parser.add_mutually_exclusive_group()
    development.add_argument("--pilot", action="store_true")
    development.add_argument("--repeat-pilot-scenes", action="store_true")
    group = parser.add_mutually_exclusive_group()
    for flag in ("audit", "resume", "reproduce"):
        group.add_argument("--" + flag, action="store_true")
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
