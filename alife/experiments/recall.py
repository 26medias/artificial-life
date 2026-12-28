"""Which parts of an individual carry a previous injury into an optical escape?"""

from __future__ import annotations

import argparse
import hashlib
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from time import monotonic

import torch

from alife.analysis.estimates import paired_curves
from alife.analysis.factorial import levels, ordered_switches, transplant
from alife.experiments import evaluate_escape as e
from alife.experiments.archive import load, save

ROOT = Path("results/escape/policies")
OUT = Path("runs/recall")
SEEDS, MODES = e.e.SEEDS, e.e.MODES
BOOT = 186201
GROUPS = {
    "record": ("keys", "effects", "occupied"),
    "synapses": ("weights",),
    "working": ("working",),
    "regulation": ("history", "phase", "drive", "pool"),
}
LEVELS = levels(GROUPS)
MASKS = {name: 1 << (3 - i) for i, name in enumerate(GROUPS)}
TESTS = {"familiar": e.Pathway(), "novel": e.Pathway(novel=True)}
METRICS = ("time", "move", "radial", "effort")
DELAYS = (8, 96)


@dataclass(frozen=True)
class Design:
    pairs: int = 256
    first: int = 186101
    batches: int = 2

    def __post_init__(self):
        if (
            any(type(v) is not int or v < 1 for v in vars(self).values())
            or self.pairs < 2
        ):
            raise ValueError("Supply paired worlds and a positive number of batches")


DEFAULT = Design()


def matched(channels, n):
    for k, value in channels.items():
        if len(value) != 2 * n or not torch.equal(value[:n], value[n:]):
            raise ValueError(f"Unmatched {k} in paired histories")


def switched(prior, code):
    state = dict(prior.memory)
    panoramas = state.pop("panoramas")
    if panoramas.any():
        raise ValueError("Expect blank retinal frames before the return")
    moved = transplant(state, GROUPS, code)
    return replace(prior, memory={**moved, "panoramas": panoramas})


class Preview:
    """Guard the identical free-choice scene and exclude effort after new contact."""

    def __init__(self, n):
        self.n = n
        self.baseline = {}

    def __call__(self, t, fields, body, obs, decision):
        if t <= 0:
            frame = {
                **obs,
                "position": body["position"],
                **{k: x for k, x in fields.items() if k.startswith("surfaces.")},
            }
            matched(frame, self.n)
            if t in self.baseline:
                if any(
                    not torch.equal(v, self.baseline[t][k]) for k, v in frame.items()
                ):
                    raise ValueError(
                        "Changed retinal image, body or path during exchange"
                    )
            else:
                self.baseline[t] = frame
        if t == 0:
            self.effort = []
        if 0 <= t < 4:
            self.effort.append(decision.actions["motor"].ne(0).reshape(2, self.n))

    def metrics(self, result):
        time = result["time"]
        effort = sum((time >= i) & v for i, v in enumerate(self.effort, 1))
        return torch.stack((time, 1 - result["rest"], result["radial"], effort), -1)


def assay(probe, model, prior, trial):
    n = probe.worlds
    matched({k: x for k, x in prior.body.items() if k != "balance"}, n)
    if (
        prior.body["feedback"].any()
        or not prior.memory["occupied"].sum(-1).eq(1).all()
        or not prior.body["balance"][:n].eq(1).all()
        or not prior.body["balance"][n:].eq(-1).all()
    ):
        raise ValueError("Expected one signed contact followed by a blank interval")
    preview = Preview(n)
    rows = {}
    for i, code in enumerate(LEVELS[: len(LEVELS) // 2]):
        past = switched(prior, code)
        response = probe.run_path(model, past, trial, capture=preview)
        rows[code], rows[LEVELS[-1 - i]] = preview.metrics(response).unbind(0)
    swapped = probe.run_path(model, switched(prior, LEVELS[-1]), trial, capture=preview)
    delta = preview.metrics(swapped) - torch.stack([rows["----"], rows["++++"]])
    if (
        not delta.isfinite().all()
        or delta[..., (0, 3)].any()
        or delta[..., 1:3].abs().max() > 2e-6
    ):
        raise ValueError("Exchanging all private parts failed to reverse both outcomes")
    return torch.stack([rows[c] for c in LEVELS])


@torch.inference_mode()
def collect(model, design=DEFAULT, device="cpu"):
    rows = {f"{d}.{k}": [] for d in DELAYS for k in TESTS}
    for seed in range(design.first, design.first + design.batches):
        probe = e.Encounter(e.Assay(pairs=design.pairs, pair_seed=seed), device)
        histories = probe.histories(model, DELAYS)
        for delay in DELAYS:
            for k, trial in TESTS.items():
                rows[f"{delay}.{k}"].append(
                    assay(probe, model, histories[delay], trial).cpu()
                )
    return {k: torch.cat(v, dim=1).tolist() for k, v in rows.items()}


def analyze(x):
    """Reduce only after checking that the switches add up within individuals."""
    changes = ordered_switches(x, GROUPS)
    total = x[-1] - x[0]
    if not torch.allclose(sum(changes.values()), total, atol=1e-10, rtol=0):
        raise ValueError("Incomplete change attribution")
    result = {
        "total": total,
        "record-synapses": changes["record"] - changes["synapses"],
        "interaction": sum(x[j | 12] - x[j | 8] - x[j | 4] + x[j] for j in range(4))
        / 4,
        **changes,
    }
    for name, bit in MASKS.items():
        result[name + ".first"] = x[bit] - x[0]
        result[name + ".last"] = x[-1] - x[15 ^ bit]
    return {k: v.mean(0) for k, v in result.items()}


def inspect(data, design=DEFAULT):
    if set(data) != {f"{d}.{k}" for d in DELAYS for k in TESTS}:
        raise ValueError("Expected both materials and both delays")
    rows = {}
    for name, array in data.items():
        x = torch.tensor(array, dtype=torch.double)
        if (
            x.shape != (len(LEVELS), design.batches * design.pairs, len(METRICS))
            or not x.isfinite().all()
        ):
            raise ValueError("Incomplete paired records")
        time, move, radial, effort = x.unbind(-1)
        if (
            not torch.equal(time, time.round())
            or time.min() < 3
            or time.max() > 15
            or not torch.equal(effort, effort.round())
            or effort.min() < 0
            or effort.max() > 4
            or (effort > time).any()
            or move.min() < 0
            or move.max() > 1
            or (radial.abs() > move + 1e-6).any()
        ):
            raise ValueError("Invalid contact times, commands or motor probabilities")
        outcomes = torch.stack((time == 15, move, radial, effort), -1)
        for k, val in analyze(outcomes).items():
            rows[name + "." + k] = val
        rows[name + ".gain"] = outcomes[0].mean(0)
        rows[name + ".injury"] = outcomes[-1].mean(0)
        rows[name + ".combinations"] = outcomes[..., 0].mean(1)
    return rows


def summarize(rows, repeats=32768):
    if set(rows) != {(mode, seed) for mode in MODES for seed in SEEDS}:
        raise ValueError("Need every actor and both eyes")
    cells = {}
    for k in rows["history", SEEDS[0]]:
        for mode in MODES:
            cells[mode + "." + k] = torch.stack([rows[mode, seed][k] for seed in SEEDS])
        cells["difference." + k] = cells["history." + k] - cells["snapshot." + k]
    return {
        "outcomes": ["escape", *METRICS[1:]],
        "levels": list(LEVELS),
        "groups": list(GROUPS),
        "seeds": list(SEEDS),
        "fits": {k: v.tolist() for k, v in cells.items()},
        **paired_curves(
            {k: v[1:] for k, v in cells.items()}, seed=BOOT, repeats=repeats
        ),
    }


def study(
    out=OUT,
    *,
    root=ROOT,
    device="cpu",
    design=DEFAULT,
    seeds=SEEDS,
    modes=MODES,
    audit=False,
    resume=False,
    reproduce=False,
    repeats=32768,
):
    if (
        not seeds
        or not modes
        or set(seeds) - set(SEEDS)
        or set(modes) - set(MODES)
        or len(set(seeds)) != len(seeds)
        or len(set(modes)) != len(modes)
        or sum((audit, resume, reproduce)) > 1
    ):
        raise ValueError("Choose unique actors and at most one archive operation")
    rows = {}
    for seed in seeds:
        for mode in modes:
            t = monotonic()
            filename = f"{mode}-{seed}.json.gz"
            path = out / filename
            config = {
                "mode": mode,
                "seed": seed,
                "design": asdict(design),
                "source": hashlib.sha256((root / filename).read_bytes()).hexdigest(),
                "groups": {k: list(v) for k, v in GROUPS.items()},
                "levels": list(LEVELS),
                "delays": list(DELAYS),
                "tests": {k: asdict(v) for k, v in TESTS.items()},
                "columns": list(METRICS),
            }
            reuse = audit or reproduce or (resume and path.exists())
            if reuse:
                archive = load(path)
                if archive["settings"] != config:
                    raise ValueError("Changed source or exchange protocol")
                data = archive["outcomes"]
            if not reuse or reproduce:
                result = collect(
                    e.e.read(root, mode, seed, device=device), design, device
                )
                if reproduce and result != data:
                    raise ValueError("Changed simulated trajectories")
                data = result
            rows[mode, seed] = scores = inspect(data, design)
            if not reuse:
                save(
                    path,
                    {
                        "settings": config,
                        "device": str(device),
                        "torch": str(torch.__version__),
                        "outcomes": data,
                    },
                )
            print(
                mode,
                seed,
                *[
                    k + "=" + str(round(float(scores["8.familiar." + k][0]), 6))
                    for k in ("total", *GROUPS, "interaction")
                ],
                "seconds",
                round(monotonic() - t, 1),
                flush=True,
            )
    if set(seeds) == set(SEEDS) and set(modes) == set(MODES):
        path = out / "summary.json"
        result = summarize(rows, repeats)
        if audit or reproduce:
            if result != load(path):
                raise ValueError("Changed estimates")
        else:
            save(path, result)
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS, choices=SEEDS)
    parser.add_argument("--modes", nargs="+", default=MODES, choices=MODES)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--audit", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--reproduce", action="store_true")
    torch.set_num_threads(2)
    study(**vars(parser.parse_args()))
