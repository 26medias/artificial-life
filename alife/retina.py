"""A particular twelve-channel instrument and its portable sensory encoder.

The engine, general image sensor and generic codecs do not require this
layout. This planar instrument is shared by the Torch and JavaScript adapters.
"""

from __future__ import annotations

import argparse
import json
from importlib.resources import files
from pathlib import Path

import torch

from .core import Sensor
from .neural.encoding import PointCodec
from .spatial import Grid, circle
from .spatial.sensors import Panorama, Receptors, basis

CHANNELS = (
    "proximity",
    "red",
    "green",
    "blue",
    "closing",
    "crossing",
    "hardness",
    "glow",
    "light",
    "scent",
    "touch",
    "selfMotion",
)


class Retina(Sensor):
    """Full, unselected planar field including short range chemical samples.

    Surface materials contain RGB-like reflectances, hardness and glow in
    that order. Optional illumination is a scalar per world. The chemical
    field is scalar and is sampled at every bearing even if vision is dark.
    """

    def __init__(
        self,
        grid: Grid,
        reach: float | str,
        *,
        count: int = 48,
        field: str | None = "stock",
        illumination: str | None = None,
    ):
        super().__init__()
        rays = circle(count)
        self.eye = Panorama(
            grid.box, rays, reach, wall=torch.tensor([0.24, 0.35, 0.32, 1.0, 0.0])
        )
        self.nose = Receptors(grid, field, rays * 0.17) if field is not None else None
        self.illumination = illumination

    @property
    def directions(self):
        return self.eye.directions

    def forward(self, state, group, rng):
        image = self.eye(state, group, rng)
        material = image["material"]
        if material.shape[-1] != 5:
            raise ValueError(
                "Retina requires material channels [red, green, blue, hardness, glow]"
            )
        b = state.groups[group].body
        motion = image["motion"]
        radial = (motion * self.directions).sum(-1)
        transverse = (
            motion[..., 1] * self.directions[:, 0]
            - motion[..., 0] * self.directions[:, 1]
        )
        velocity = (b["velocity"].unsqueeze(-2) @ basis(b).transpose(-1, -2)).squeeze(
            -2
        )
        own = velocity @ self.directions.T
        light = (
            torch.ones_like(radial)
            if self.illumination is None
            else (state.fields[self.illumination].reshape(-1, 1, 1).expand_as(radial))
        )
        chemical = (
            self.nose(state, group, rng)["samples"].squeeze(-1)
            if self.nose is not None
            else torch.zeros_like(radial)
        )
        frame = torch.cat(
            (
                image["proximity"][..., None],
                material[..., :3] * light[..., None],
                torch.stack(
                    [(-7 * radial).clamp(-1, 1), (7 * transverse).clamp(-1, 1)], -1
                ),
                material[..., 3:],
                torch.stack(
                    (
                        light,
                        (16 * chemical).tanh(),
                        image["touch"],
                        (11 * own).clamp(-1, 1),
                    ),
                    -1,
                ),
            ),
            -1,
        )
        return {"frame": frame}


def pretrained() -> PointCodec:
    """Load the bundled reference weights without consuming caller randomness."""
    source = files("alife").joinpath("assets/retina.json")
    with torch.random.fork_rng(devices=[]):
        model = PointCodec(len(CHANNELS), 8, 24)
    model.load_state_dict(
        {key: torch.tensor(v) for key, v in json.loads(source.read_text()).items()}
    )
    return model.eval()


def samples(path: Path):
    if path.stat().st_size != 6000 * 48 * len(CHANNELS) * 4:
        raise ValueError("Regenerate the input using node tools/sensory-data.cjs")
    data = torch.from_file(str(path), size=6000 * 48 * len(CHANNELS)).reshape(
        -1, len(CHANNELS)
    )
    return data[: 5500 * 48], data[5500 * 48 :]


def train(path: Path, device: str, seed: int, latent: int = 8, updates: int = 1800):
    x, y = (t.to(device) for t in samples(path))
    model = fit(x, seed, latent, updates)
    with torch.no_grad():
        per_channel = (model(y) - y).square().mean(0)
        result = {
            "mse": per_channel.mean().item(),
            "mean_baseline": (y - x.mean(0)).square().mean().item(),
            "per_channel": per_channel.tolist(),
        }
    return model.cpu().eval(), result


def fit(x: torch.Tensor, seed: int, latent: int = 8, updates: int = 1800):
    torch.manual_seed(seed)
    device = x.device
    model = PointCodec(x.shape[-1], latent, 24).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=0.008)
    for _ in range(updates):
        inputs = x[torch.randint(len(x), (1024,), device=device)]
        loss = (model(inputs) - inputs).square().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return model.eval()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=Path("runs/rays.bin"))
    cli.add_argument("--out", type=Path, default=Path("runs/retina"))
    cli.add_argument("--seed", type=int, default=859)
    cli.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = cli.parse_args()
    torch.set_num_threads(2)
    model, result = train(args.data, args.device, args.seed)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "errors.json").write_text(json.dumps(result, indent=2) + "\n")
    (args.out / "retina.json").write_text(
        json.dumps({k: v.tolist() for k, v in model.state_dict().items()}) + "\n"
    )
    print(result)
