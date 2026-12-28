"""Can a private association predict what an unfamiliar smell will look like?"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from pathlib import Path
from time import monotonic

import torch
import torch.nn.functional as F

from alife.analysis.estimates import paired_curves
from alife.core import Layout, RandomStream
from alife.experiments.archive import load, save
from alife.experiments.evaluate_coincidence import (
    CASES,
    MEASURES,
    contacts,
    probes,
    remember,
    responses,
)
from alife.habitats.trails import Trails, environment, sense
from alife.neural.memory import Episodes
from alife.neural.pairing import Pairing

BOOT = 168151
RATES = {"slow": 0.1, "fast": 0.5}
ARMS = ("paired", "swapped", "stable", "changed")
CONTROLS = ("vision", "donor", "reordered")
SCENE = Trails()


@dataclass(frozen=True)
class Design:
    worlds: int = 8192
    batch: int = 128
    seed: int = 168031
    times: tuple[int, ...] = (0, 2, 4, 8, 16, 32, 64)

    def __post_init__(self):
        if (
            self.batch < 2
            or self.worlds < self.batch
            or self.worlds % self.batch
            or len(self.times) < 2
            or self.times[0] != 0
            or tuple(sorted(set(self.times))) != self.times
            or any(type(k) is not int or k % 2 for k in self.times)
        ):
            raise ValueError(
                "Use complete batches and distinct even checkpoints from zero"
            )


def wiring(layout, channels, seed, index, stage):
    """Observer-only connection order for the chemical channels on each body."""
    rng = RandomStream(seed, layout.device, "wires", str(index), str(stage))
    return rng.uniform(layout.worlds, channels).argsort(-1)


def visual(frames):
    return F.normalize(frames.mean((-3, -2)), dim=-1, eps=1e-6)


def chemical(frames, order):
    # The permutation is the same at every site and tick, so it commutes
    # with averaging. The learning module receives only the resulting vector.
    pooled = frames.mean((-3, -2)).gather(-1, order)
    return F.normalize(pooled - pooled.mean(-1, keepdim=True), dim=-1, eps=1e-6)


def transplant(weights, donor_order, recipient_order):
    """An observer can reconnect a donated matrix with access to both wirings."""
    rows = donor_order.argsort(-1).gather(-1, recipient_order)
    return weights.gather(-2, rows[:, None, :, None].expand_as(weights))


def pair_step(link, state, readings, order, *, swap=False):
    """Both arms get both views and both odors, in two complete observations."""
    for a, b in ((0, 1), (1, 0)):
        target = visual(readings[a]["light"])
        source = chemical(readings[b if swap else a]["odor"], order)
        state = link.observe(state, source[:, None], target[:, None])
    return state


def practice(design, index, cfg, layout, orders, links):
    # Forking copies references to read-only tensors. observe always returns new state.
    states = {
        (k, arm): link.initial(layout)
        for k, link in links.items()
        for arm in ("paired", "swapped")
    }
    snapshots = {}

    def keep(t):
        if t in design.times:
            for (k, arm), state in states.items():
                snapshots[k, arm, t] = state

    for stage in range(2):
        if stage:
            states = {
                (k, arm): states[k, "paired"]
                for k in links
                for arm in ("stable", "changed")
            }
        keep(0)
        for t in range(0, design.times[-1], 2):
            readings = [
                sense(
                    cfg,
                    environment(
                        cfg,
                        layout.worlds,
                        design.seed,
                        f"practice.{index}.{stage}.{j}",
                        device=layout.device,
                    ),
                )
                for j in (t, t + 1)
            ]
            for (k, arm), old in states.items():
                states[k, arm] = pair_step(
                    links[k],
                    old,
                    readings,
                    orders[int(arm == "changed")],
                    swap=arm == "swapped",
                )
            keep(t + 2)
    return snapshots


@torch.inference_mode()
def histories(design, index, *, cfg=SCENE, device="cpu"):
    layout = Layout(design.batch, 1, torch.device(device))
    orders = [wiring(layout, cfg.compounds, design.seed, index, k) for k in (0, 1)]
    links = {
        k: Pairing(cfg.compounds, cfg.window.channels, rate=r) for k, r in RATES.items()
    }
    snapshots = practice(design, index, cfg, layout, orders, links)
    # The supervised two-contact memory exists only in the probe branch.
    past, signs, identity = contacts(cfg, layout, design.seed, index)
    records = Episodes(cfg.window.channels, 1, 2, recency=0.0).to(device)
    trace = remember(records, layout, [visual(p["light"]) for p in past], signs)
    returns = {name: probes(cfg, identity, design.seed, index, name) for name in CASES}
    odors = {
        name: [chemical(p["odor"], orders[0]) for p in pair]
        for name, pair in returns.items()
    }
    rewired = [chemical(p["odor"], orders[1]) for p in returns["ordinary"]]

    def read(keys):
        return responses(records, trace, keys, signs).double().mean(0)

    def test(weights, values):
        # Rate affects writing only. The same projection reads every arm.
        return read([links["slow"](weights, y[:, None])[:, 0] for y in values])

    output = {}
    for k in links:
        for arm in ARMS:
            values = rewired if arm == "changed" else odors["ordinary"]
            output[f"{k}.{arm}"] = torch.stack(
                [test(snapshots[k, arm, t], values) for t in design.times]
            )
    end = design.times[-1]
    for arm in ("paired", "swapped"):
        output[f"transfer.{arm}"] = torch.stack(
            [test(snapshots["slow", arm, end], odors[name]) for name in CASES]
        )
    other = snapshots["slow", "paired", end].roll(1, 0)
    repaired = transplant(other, orders[0].roll(1, 0), orders[0])
    output["controls"] = torch.stack(
        [
            read([visual(p["light"]) for p in returns["ordinary"]]),
            test(other, odors["ordinary"]),
            test(repaired, odors["ordinary"]),
        ]
    )
    return {k: row.tolist() for k, row in output.items()}


def estimates(batches, design, *, repeats=32768):
    expected = {f"{k}.{arm}": len(design.times) for k in RATES for arm in ARMS}
    expected.update(
        {
            "transfer.paired": len(CASES),
            "transfer.swapped": len(CASES),
            "controls": len(CONTROLS),
        }
    )
    if len(batches) != design.worlds // design.batch or any(
        set(row) != set(expected) for row in batches
    ):
        raise ValueError("Missing observations or incorrect batch count")
    data = {}
    for k, size in expected.items():
        v = torch.tensor([row[k] for row in batches], dtype=torch.float64)
        if (
            v.shape != (len(batches), size, len(MEASURES))
            or not v.isfinite().all()
            or v.abs().max() > 1
            or v[:, :, [0, 2, 3]].min() < 0
            or (v[:, :, 3] > v[:, :, 0]).any()
            or (v[:, :, 1].abs() > v[:, :, 2] + 1e-6).any()
        ):
            raise ValueError("Invalid recall measurements")
        data[k] = v

    for k in RATES:
        for arm in ("paired", "swapped"):
            if (data[f"{k}.{arm}"][:, 0, 0] != 0.5).any():
                raise ValueError("A blank map must give tied evidence")
        if not torch.equal(data[f"{k}.paired"][:, -1], data[f"{k}.stable"][:, 0]):
            raise ValueError("The unchanged branch must inherit the paired weights")
    for arm in ("paired", "swapped"):
        x = data[f"transfer.{arm}"]
        if not torch.equal(x[:, CASES.index("ordinary")], data[f"slow.{arm}"][:, -1]):
            raise ValueError("Probe changed between arms")
        if (x[:, CASES.index("absent"), 0] != 0.5).any():
            raise ValueError("With the returning source absent the two probes must tie")

    for k in RATES:
        data[f"{k}.paired_minus_swapped"] = data[f"{k}.paired"] - data[f"{k}.swapped"]
        data[f"{k}.changed_minus_stable"] = data[f"{k}.changed"] - data[f"{k}.stable"]
        data[f"{k}.recovery"] = data[f"{k}.changed"] - data[f"{k}.changed"][:, :1]
    for arm in ARMS:
        data["fast_minus_slow." + arm] = data["fast." + arm] - data["slow." + arm]
    data["own_minus_controls"] = data["slow.paired"][:, -1:] - data["controls"]
    data["transfer.paired_minus_swapped"] = (
        data["transfer.paired"] - data["transfer.swapped"]
    )
    arrays = {
        f"{k}.{m}": v[:, :, j] for k, v in data.items() for j, m in enumerate(MEASURES)
    }
    return paired_curves(arrays, seed=BOOT, repeats=repeats)


def study(
    out, *, design=Design(), device="cpu", audit=False, reproduce=False, repeats=32768
):
    path = out / "batches.json.gz"
    result = out / "summary.json"
    start = monotonic()
    settings = {
        "scene": asdict(SCENE),
        "design": {**asdict(design), "times": list(design.times)},
        "rates": RATES,
        "cases": list(CASES),
        "controls": list(CONTROLS),
        "measures": list(MEASURES),
    }
    if audit or reproduce:
        report = load(path)
        if report["settings"] != settings:
            raise ValueError("Archived conditions do not match")
        if reproduce and str(device) != report["device"]:
            raise ValueError("Use the recorded device for exact replay")
    else:
        report = {
            "settings": settings,
            "torch": str(torch.__version__),
            "device": str(device),
            "observations": [],
        }
    if not audit or reproduce:
        for i in range(design.worlds // design.batch):
            row = histories(design, i, device=device)
            if reproduce:
                if report["observations"][i] != row:
                    raise ValueError(f"Replay changed batch {i}")
            else:
                report["observations"].append(row)
            if not (i + 1) % 8:
                print(
                    "batches",
                    i + 1,
                    "seconds",
                    round(monotonic() - start, 1),
                    flush=True,
                )
    summary = estimates(report["observations"], design, repeats=repeats)
    data = {"settings": settings, "summary": summary}
    if audit or reproduce:
        if load(result) != data:
            raise ValueError("Estimates do not match the observations")
    else:
        save(path, report)
        save(result, data)
    for key in (
        "slow.paired",
        "slow.swapped",
        "slow.changed",
        "fast.changed",
        "controls",
    ):
        print(
            key, *[round(v, 4) for v in summary["estimates"][key + ".correct"]["mean"]]
        )
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("runs/rewiring"))
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--audit", action="store_true")
    parser.add_argument("--reproduce", action="store_true")
    study(**vars(parser.parse_args()))
