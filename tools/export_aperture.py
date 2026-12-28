"""Export learned viewpoint values and independent reference measurements."""

from dataclasses import asdict

import torch

from alife.experiments import aperture
from alife.experiments.evaluate_aperture import CFG, EYE, Assay, measure, scenes
from tools.export_looming import ROOT, encode, encoder


def dense(block):
    return [
        {
            "weight": m.weight.detach().flatten().tolist(),
            "bias": m.bias.detach().tolist(),
        }
        for m in block
        if isinstance(m, torch.nn.Linear)
    ]


@torch.inference_mode()
def export(root=ROOT / "results/aperture/policies", seed=aperture.SEEDS[0]):
    weights = {"seed": seed, "camera": asdict(CFG), "eye": asdict(EYE)}
    checks = []
    models = {}
    for mode in aperture.MODES:
        _, eye, policy = aperture.read(root, mode, seed)
        models[mode] = (eye, policy)
        weights[mode] = {
            **encoder(eye),
            "local": dense(policy.local),
            "value": dense(policy.value),
        }
    assay = Assay(block=4, ordinary_seed=160241, pair_seed=160249, fixed_seed=160253)
    for group in ("ordinary", "clear", "clutter", "fixed"):
        for scene in scenes(group, 0, assay):
            tests = {
                k: measure(*group_models, scene) for k, group_models in models.items()
            }
            for i in range(assay.block):
                objects = [
                    {
                        "p": scene.position[i, j].tolist(),
                        "v": scene.velocity[i, j].tolist(),
                        "r": scene.radius[i, j].item(),
                        "color": scene.color[i, j].tolist(),
                    }
                    for j in range(CFG.surfaces)
                    if scene.active[i, j]
                ]
                checks.append(
                    {
                        "group": group,
                        "objects": objects,
                        "touch": bool(tests["ordinary"].contact[i]),
                        "pixels": [
                            [
                                next(
                                    (
                                        n
                                        for n, o in enumerate(objects)
                                        if o["color"] == p
                                    ),
                                    -1,
                                )
                                for p in row
                            ]
                            for row in tests["ordinary"].views[i].tolist()
                        ],
                        "values": {k: v.gains[i].tolist() for k, v in tests.items()},
                        "probability": {
                            k: v.logits[i].sigmoid().tolist() for k, v in tests.items()
                        },
                        "inverted": {
                            k: v.reversed_logits[i].sigmoid().tolist()
                            for k, v in tests.items()
                        },
                    }
                )
    return weights, checks


if __name__ == "__main__":
    torch.set_num_threads(2)
    weights, examples = export()
    (ROOT / "docs/active-eyes.json").write_text(encode(weights))
    (ROOT / "tests/aperture-fixture.json").write_text(encode(examples))
