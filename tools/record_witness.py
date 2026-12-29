"""Export unselected paired histories, optical noise and trained observer weights.

The browser can vary the light reaching the eye while keeping the physical
histories, random draws and the archives used for reference unchanged.
"""

import argparse
from dataclasses import replace
from pathlib import Path

import torch

from alife.analysis import witness as a
from alife.analysis.measurements import encode_floats, floats
from alife.experiments import evaluate_witness as test
from alife.experiments import witness as train
from alife.experiments.archive import load, save
from alife.habitats import witness as h

OUTPUT = Path("docs/witness")
ROOT = Path("results/witness")
EYE = (("populations", h.OBSERVER, "sensor"), 0)
COUNT = 16
SCENES = (*h.OPTICS, "offset")
EDITS = (*SCENES, *a.EDITS)


def hits(eye, state):
    """Which surface supplied a sample? For drawing and recomputing light only."""
    f = state.fields
    origin = torch.zeros_like(f["bearing"])
    if state.tick == eye.cfg.offer:
        scene = h.layer(
            0.32 * f["bearing"], 0.105, 8 * torch.ones_like(origin[..., :1])
        )
    elif state.tick >= 4:
        return origin.new_zeros((state.worlds, eye.cfg.rays), dtype=torch.long)
    else:
        mode = "rotated" if state.tick >= 2 and eye.mode == "rotated" else "visible"
        scene = h.surfaces(f, torch.ones_like(f["available"]), mode)
        tags = torch.arange(1, 8, device=state.device, dtype=origin.dtype)
        scene = replace(scene, material=tags.view(1, 7, 1).expand(state.worlds, -1, -1))
    return (
        h.cast(
            h.BOX,
            scene,
            origin,
            origin,
            eye.axes.expand(state.worlds, 1, 2, 2),
            eye.rays,
            eye.reach,
        )
        .material[:, 0, :, 0]
        .long()
    )


def verify_light(state, mode, ids, noise, observed):
    """Check that display geometry plus the exported noise reconstruct the sensor."""
    f = state.fields
    integrity = state.groups[h.FEEDERS].body["integrity"]
    if mode == "constant":
        integrity = torch.ones_like(integrity)
    if mode == "reverse":
        integrity = integrity.flip(1)
    sources = torch.cat(
        (
            torch.zeros_like(f["materials"][:, :1]),
            f["other" if mode == "unrelated" else "materials"],
            f["coatings"] * integrity.unsqueeze(-1),
            f["background"],
            h.probe_material(f),
        ),
        1,
    )
    clean = sources.gather(1, ids.unsqueeze(-1).expand(-1, -1, sources.shape[-1]))
    if not torch.equal(clean + noise, observed):
        raise ValueError("The scene and noise do not reconstruct the original spectrum")


def reference(records, n, count):
    """Extract predictions for the first subjects of the first test batch."""
    shape = torch.Size([2, n])
    return {k: floats(records[k]["p"], shape)[:, :count] for k in EDITS}


@torch.inference_mode()
def capture(brain, seed, device, design, count, expected, draw):
    if not 0 < count <= design.worlds:
        raise ValueError("Choose a prefix of the first batch")
    first = ((seed + 1000) << 32) + 1
    worlds = design.worlds
    origin = {}
    models = {}
    noises = None
    for arm in SCENES:
        engine = a.apparatus(brain, arm, device)
        eye = engine.groups[h.OBSERVER].sensor
        start = engine.start(worlds, seed=first)
        before, draws = a.before_offer(engine, worlds, first)
        if not torch.equal(draws.series[a.MOTOR][-1, :count, 0].cpu(), draw):
            raise ValueError("The shared motor draw changed")
        outputs = {arm: a.offer(engine, before, draws)}
        if arm == "visible":
            origin = {
                k: v[:count].cpu()
                for k, v in start.fields.items()
                if k not in ("harm", "available")
            }
            for edit in a.EDITS:
                outputs[edit] = a.offer(engine, a.intervene(before, edit), draws)
        if arm == "offset":
            origin["offset"] = start.fields["incoming"][:count].cpu()
        for key, values in outputs.items():
            if not torch.equal(values[:, :count, 0].cpu(), expected[key]):
                raise ValueError(f"Predictions changed for {key}")
        # Exclude unused draws in the long-delay test and keep the exact probe draw.
        ticks = [*range(eye.cfg.offer), draws.steps - 1]
        errors = draws.series[EYE][ticks, :, 0] * eye.cfg.noise
        if noises is None:
            noises = errors
        if not torch.equal(noises, errors) or not torch.equal(*errors.chunk(2, 1)):
            raise ValueError("Observation noise changed between conditions")
        ids = []
        state = a.assignment(start)
        for t, tick in enumerate(ticks):
            key = hits(eye, state)
            if not torch.equal(*key.chunk(2)):
                raise ValueError("Paired scenes disagree on geometry")
            step = engine(state, stream=draws.at(tick))
            image = step.records[h.OBSERVER].observations["spectrum"][:, 0]
            verify_light(state, arm, key, errors[t], image)
            state = step.state
            ids.append(key[:count])
        models[arm] = torch.stack(ids, 1).cpu()
    normal = models["visible"]
    for arm, maps in models.items():
        match = normal.clone()
        if arm == "offset":
            match[:, :2] = maps[:, :2]
        if arm == "rotated":
            match[:, 2:4] = maps[:, 2:4]
        if not torch.equal(match, maps):
            raise ValueError("Display edit changed an unexpected bearing")
    if (
        normal[:, 4:7].any()
        or not torch.equal(normal[:, 2], normal[:, 3])
        or not torch.equal(models["rotated"][:, 2], models["rotated"][:, 3])
    ):
        raise ValueError("Unexpected change during stationary phase")
    return [
        {
            **{k: x[i].tolist() for k, x in origin.items()},
            "draw": draw[i].item(),
            "noise": encode_floats(noises[:, i].cpu()),
            "hits": {
                "early": normal[i, :2].tolist(),
                "later": normal[i, 2].tolist(),
                "probe": normal[i, 7].tolist(),
                "offset": models["offset"][i, :2].tolist(),
                "rotated": models["rotated"][i, 2].tolist(),
            },
        }
        for i in range(count)
    ]


@torch.inference_mode()
def record(root, seed, device, *, count=COUNT, design=a.DESIGN, fit=train.learn.FIT):
    n = design.worlds * design.batches
    output = {"seed": seed, "models": {}, "retention": train.SPEC.retention}
    shared = None
    for name, directory, sampling in (
        ("paired", root / "paired", replace(fit, paired=True)),
        ("independent", root, replace(fit, paired=False)),
    ):
        policies = directory / "policies"
        archived = load(directory / "evaluation" / f"{seed}.json.gz")
        if archived["settings"] != test.settings(seed, None, design, policies=policies):
            raise ValueError("Evaluation and training archives disagree")
        records = archived["records"]
        a.inspect(records, design)
        draw = floats(records["draw"], torch.Size([n]))[:count]
        expected = reference(records, n, count)
        brain = train.read(seed, policies=policies, fit=sampling)
        weights = {
            k: v.tolist()
            for k, v in brain.named_parameters()
            if not k.startswith(("field.codec.2.", "field.codec.4."))
        }
        output["models"][name] = {
            "weights": weights,
            "reference": {k: v.tolist() for k, v in expected.items()},
        }
        scenes = capture(brain, seed, device, design, count, expected, draw)
        if shared is not None and shared != scenes:
            raise ValueError("Training methods faced different scenes")
        shared = scenes
    output["worlds"] = shared
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--out", type=Path, default=OUTPUT)
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--seeds", type=int, nargs="+", choices=train.SEEDS, default=train.SEEDS
    )
    parser.add_argument("--audit", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    for seed in args.seeds:
        item = record(args.root, seed, args.device)
        path = args.out / f"{seed}.json"
        if args.audit:
            if load(path) != item:
                raise ValueError("Recorded scene or controller changed")
        else:
            save(path, item)
        print("verified", seed, flush=True)


if __name__ == "__main__":
    main()
