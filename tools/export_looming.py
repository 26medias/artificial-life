"""Export the first two fitted eyes and independent physics checks for the browser."""

import json
from dataclasses import asdict
from pathlib import Path

import torch

from alife.experiments.looming import CAMERA, MODES, SEEDS, expose, read
from alife.habitats.optics import ambiguous, matching, sense

ROOT = Path(__file__).resolve().parents[1]
FITS = ROOT / "results/looming/policies"
EXPORT = ROOT / "docs/eyes.json"
CHECK = ROOT / "tests/optical-fixture.json"


def encoder(model):
    """Keep the convolution and contact weights in output-major order."""
    layers = []
    for module in model.encoder:
        if isinstance(module, torch.nn.Conv1d):
            layers.append(
                {
                    "dilation": module.dilation[0],
                    "kernel": module.kernel_size[0],
                    "weight": module.weight.flatten().tolist(),
                    "bias": module.bias.tolist(),
                }
            )
    return {
        "layers": layers,
        "weight": model.contact.weight.flatten().tolist(),
        "bias": model.contact.bias.tolist(),
    }


@torch.no_grad()
def export():
    seed = SEEDS[0]
    fits = {k: read(FITS, k, seed) for k in MODES}
    scenes = {**matching(CAMERA, 3, 159211), **ambiguous(CAMERA, 3, 159223)}
    examples = []
    for k, scene in scenes.items():
        batch = sense(CAMERA, scene)
        expected = {
            mode: model(expose(batch.images, mode))[0].softmax(-1)
            for mode, model in fits.items()
        }
        for i in range(len(scene.position)):
            objects = [
                {
                    "p": scene.position[i, j].tolist(),
                    "v": scene.velocity[i, j].tolist(),
                    "r": scene.radius[i, j].item(),
                    "color": scene.color[i, j].tolist(),
                }
                for j in range(CAMERA.surfaces)
                if scene.active[i, j]
            ]
            examples.append(
                {
                    "trial": k,
                    "objects": objects,
                    "rays": [
                        [
                            next(
                                (
                                    n
                                    for n, ob in enumerate(objects)
                                    if ob["color"] == pixel
                                ),
                                -1,
                            )
                            for pixel in frame
                        ]
                        for frame in batch.images[i].tolist()
                    ],
                    "port": batch.port[i].item(),
                    "prediction": {m: p[i].tolist() for m, p in expected.items()},
                }
            )
    return {
        "seed": seed,
        "camera": asdict(CAMERA),
        **{k: encoder(m) for k, m in fits.items()},
    }, examples


def encode(data):
    return json.dumps(data, allow_nan=False, separators=(",", ":")) + "\n"


if __name__ == "__main__":
    model, check = export()
    EXPORT.write_text(encode(model))
    CHECK.write_text(encode(check))
