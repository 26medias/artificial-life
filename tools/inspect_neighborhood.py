"""Rotate only the writer's current context on the original held-out histories."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import torch
from torch import nn

from alife.analysis import witness as a
from alife.analysis.estimates import paired_blocks
from alife.analysis.measurements import encode_floats, floats
from alife.experiments import evaluate_neighborhood as test
from alife.experiments import neighborhood as fit
from alife.experiments.archive import load, save

ROOT = Path("results/neighborhood")
BOOT = 248202
OFFSETS = tuple(range(-28, 33, 4))
DISTANCES = tuple(sorted({abs(i) for i in OFFSETS}))


class Shift(nn.Module):
    """Key i receives the context centered on i + offset. Hold the earlier key fixed."""

    def __init__(self, context, offset):
        super().__init__()
        if offset not in OFFSETS:
            raise ValueError("Unknown displacement")
        self.offset = offset
        self.context = context

    def forward(self, code):
        values = self.context(code)
        return values.roll(-self.offset, -2)


@torch.inference_mode()
def generate(brain, seed, design, reference, device):
    """Rerun the physical engine with the original optical and motor noise."""
    out = {}
    for offset in OFFSETS:
        engine = a.apparatus(brain, "visible", device, scenes=test.SCENES)
        memory = engine.groups[a.OBSERVER].controller.field
        memory.context = Shift(memory.context, offset)
        draws = []
        values = []
        for k in range(design.batches):
            state, table = a.before_offer(
                engine, design.worlds, ((seed + 1000) << 32) + 1 + k
            )
            draws.append(table.series[a.MOTOR][-1, : design.worlds, 0])
            values.append(a.offer(engine, state, table))
        if encode_floats(torch.cat(draws).cpu()) != reference["draw"]:
            raise ValueError("Motor draws changed while moving the writer")
        values = torch.cat(values, 1)
        if not torch.equal(values[..., 0] > torch.cat(draws), values[..., 1].bool()):
            raise ValueError("Action sampling changed")
        out[str(offset)] = encode_floats(values[..., 0].cpu())
    return out


def measure(data, reference, design):
    n = design.worlds * design.batches
    if set(data) != {str(offset) for offset in OFFSETS}:
        raise ValueError("Missing context displacement")
    if data["0"] != reference["visible"]["p"]:
        raise ValueError("Center of the sweep disagrees with the original trial")
    draw = floats(reference["draw"], torch.Size([n]))
    rows = []
    for offset in OFFSETS:
        p = floats(data[str(offset)], torch.Size([2, n]))
        if ((p < 0) | (p > 1)).any():
            raise ValueError("Invalid motor probability")
        safe, harmful = p.mean(-1)
        opens = (p > draw).double().mean(-1)
        rows.append(
            torch.stack((safe, harmful, safe - harmful, (opens[0] - opens[1]) / 2))
        )
    matrix = torch.stack(rows)
    # Average both signs only where there are two distinct orientations.
    by_amount = torch.stack(
        [matrix[torch.tensor(OFFSETS).abs() == d].mean(0) for d in DISTANCES]
    )
    names = ("safe", "harmful", "gap", "net")
    return {
        **dict(zip(names, matrix.unbind(-1), strict=True)),
        **{
            "magnitude." + k: v
            for k, v in zip(names, by_amount.unbind(-1), strict=True)
        },
        "center-quarter": (by_amount[0, 2] - by_amount[4, 2]).view(1),
        "center-opposite": (by_amount[0, 2] - by_amount[8, 2]).view(1),
    }


def trial(
    root, out, seed, *, device="cpu", design=a.DESIGN, schedule=fit.FIT, operation=None
):
    evaluation = root / "evaluation" / f"{seed}.json.gz"
    policies = root / "policies"
    saved = load(evaluation)
    if saved["settings"] != test.settings(seed, None, design, policies=policies):
        raise ValueError("Different weights or test scenes")
    original = saved["records"]["local"]
    a.inspect(original, design, scenes=test.SCENES)
    setup = {
        "seed": seed,
        "offsets": list(OFFSETS),
        "evaluation": hashlib.sha256(evaluation.read_bytes()).hexdigest(),
    }
    path = out / f"{seed}.json.gz"
    reuse = operation in ("audit", "reproduce") or (
        operation == "resume" and path.exists()
    )
    if reuse:
        row = load(path)
        if row["settings"] != setup:
            raise ValueError("Sweep or original trial changed")
        data = row["probabilities"]
    if not reuse or operation == "reproduce":
        local = fit.read(policies, seed, fit=schedule)["local"]
        fresh = generate(local, seed, design, original, device)
        if reuse and data != fresh:
            raise ValueError("A shifted prediction changed")
        data = fresh
    result = measure(data, original, design)
    if not reuse:
        save(
            path,
            {
                "settings": setup,
                "probabilities": data,
                "device": str(device),
                "torch": str(torch.__version__),
            },
        )
    return result


def study(root, out, *, seeds=fit.SEEDS, operation=None, device="cpu"):
    if not seeds or len(seeds) != len(set(seeds)) or set(seeds) - set(fit.SEEDS):
        raise ValueError("Use distinct trained observers")
    fits = {}
    for seed in seeds:
        result = trial(root, out, seed, device=device, operation=operation)
        fits[seed] = result
        print(
            seed,
            "shift",
            *(round(float(x), 5) for x in result["magnitude.gap"]),
            flush=True,
        )
    if set(seeds) == set(fit.SEEDS):
        data = paired_blocks(fits, fit.SEEDS, development=1, seed=BOOT)
        data.update(offsets=list(OFFSETS), distances=list(DISTANCES))
        target = out / "summary.json"
        if operation in ("audit", "reproduce"):
            if load(target) != data:
                raise ValueError("Changed shift estimates")
        else:
            save(target, data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--out", type=Path, default=ROOT / "shift")
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--seeds", type=int, nargs="+", choices=fit.SEEDS, default=fit.SEEDS
    )
    group = parser.add_mutually_exclusive_group()
    for operation in ("audit", "resume", "reproduce"):
        group.add_argument(
            "--" + operation, action="store_const", const=operation, dest="operation"
        )
    torch.set_num_threads(1)
    study(**vars(parser.parse_args()))
