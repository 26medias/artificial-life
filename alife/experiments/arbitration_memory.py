"""What stays in a gate after transferring its private state between habitats?"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from time import monotonic

import torch

from alife.analysis.estimates import paired_curves
from alife.analysis.factorial import contrasts, levels, transplant
from alife.experiments import arbitration as a
from alife.experiments import evaluate_arbitration as e
from alife.experiments.archive import load, save

PARTS = {"pool": ("pool", "drive", "phase"), "history": ("history",)}
TIME = a.d.LIGHT.night
BOOT = 175051


@dataclass(frozen=True)
class Design:
    lives: int = 2048
    worlds: int = 512
    recipient: int = 174901
    single: int = 175001
    crowd: int = 175021

    def __post_init__(self):
        if (
            min(self.lives, self.worlds) < 1
            or self.worlds * a.d.DEFAULT.population.founders < self.lives
            or min(
                abs(x - y)
                for x, y in (
                    (self.single, self.crowd),
                    (self.recipient, self.single),
                    (self.recipient, self.crowd),
                )
            )
            < len(a.SEEDS)
        ):
            raise ValueError("Use enough donors and independent schedules")


DEFAULT = Design()


def private(pop):
    return {k[2:]: v for k, v in pop.memory.items() if k.startswith("g.")}


def transfer(state, tensors):
    """Change only the gate. Reuse the recipient's other private and shared state."""
    pop = state.groups[a.SINGLE]
    orig = private(pop)
    if tensors.keys() != orig.keys() or any(
        v.shape != orig[k].shape
        or v.dtype != orig[k].dtype
        or v.device != orig[k].device
        for k, v in tensors.items()
    ):
        raise ValueError("A donor needs the same gate state")
    update = {**pop.memory, **{"g." + k: v for k, v in tensors.items()}}
    return replace(
        state, groups={**state.groups, a.SINGLE: replace(pop, memory=update)}
    )


def donors(single, crowd, n):
    chosen = crowd.alive & (crowd.age == a.d.LIGHT.day) & (crowd.generation == 0)
    indices = chosen.nonzero()
    if (
        len(indices) < n
        or single.alive.shape != (n, 1)
        or not single.alive.all()
        or (single.age != a.d.LIGHT.day).any()
    ):
        raise ValueError("Need surviving founders of the same age")
    isolated = private(single)
    shared = {k: v[chosen][:n, None] for k, v in private(crowd).items()}
    pairs = {k: torch.cat((x, shared[k]), 0) for k, x in isolated.items()}
    # Period one overwrites drive on the first shared reading. Phase is zero.
    if pairs["phase"].any():
        raise ValueError("Gates must update at every decision")
    return (
        {
            arm: {k: x[:n] for k, x in transplant(pairs, PARTS, arm).items()}
            for arm in levels(PARTS)
        },
        len(indices),
        indices[:n].tolist(),
    )


def replay(gate, features, state):
    out = []
    for frame in features:
        state, w, _ = gate(frame, state)
        out.append(w)
    return torch.stack(out)


def passive(gate, features, weights, original, replacements):
    if not torch.equal(replay(gate, features, original), weights):
        raise ValueError("Changed output on identical gate inputs")
    scores = {
        arm: replay(gate, features, x).double() for arm, x in replacements.items()
    }
    scores["own"] = weights.double()
    tv = features[..., -1].double()
    terms = {
        "pool": (("++", "-+"), ("+-", "--")),
        "history": (("++", "+-"), ("-+", "--")),
        "both": (("++", "--"),),
    }
    result = {k: v.mean((1, 2)).tolist() for k, v in scores.items()}
    result["disagreement"] = tv.mean((1, 2)).tolist()
    for label, pairs in terms.items():
        diff = torch.stack([(scores[u] - scores[v]).abs() for u, v in pairs]).mean(0)
        result[label + ".absolute"] = diff.mean((1, 2)).tolist()
        result[label + ".tv"] = (diff * tv).mean((1, 2)).tolist()
    return result


@torch.inference_mode()
def measure(brain, seed, design=DEFAULT):
    index = a.SEEDS.index(seed)
    device = next(brain.parameters()).device
    sim = a.sparse(brain).to(device)
    communal = a.crowded(brain).to(device)
    start, first = e.daylight(sim, a.SINGLE, design.lives, design.recipient + index)
    one, _ = e.daylight(sim, a.SINGLE, design.lives, design.single + index)
    many, _ = e.daylight(communal, a.d.GROUP, design.worlds, design.crowd + index)
    banks, available, rows = donors(
        one.groups[a.SINGLE], many.groups[a.d.GROUP], design.lives
    )
    state = start
    frames = []
    weights = []
    hist = []
    for _ in range(TIME):
        step = sim(state)
        r = step.records[a.SINGLE]
        frames.append(r.signals["features"])
        weights.append(r.signals["weight"])
        hist.append(
            (r.actions["motor"].view(-1, 1) == torch.arange(9, device=device)).sum(0)
        )
        state = step.state
    scores = passive(
        brain.gate,
        torch.stack(frames),
        torch.stack(weights),
        private(start.groups[a.SINGLE]),
        banks,
    )
    active = {
        k: e.night(sim, a.SINGLE, transfer(start, banks[k])) for k in ("++", "--")
    }
    return {
        "scores": scores,
        "available": available,
        "donors": rows,
        "day": first.tolist(),
        "actions": torch.stack(hist).tolist(),
        "night": active,
    }


def inspect(row, mode, design=DEFAULT):
    n = design.lives
    donors = e.integers(row["donors"], (n, 2))
    actions = e.integers(row["actions"], (TIME, 9))
    founders = a.d.DEFAULT.population.founders
    rank = donors[:, 0] * founders + donors[:, 1]
    if (
        mode not in a.MODES
        or donors[:, 0].max() >= design.worlds
        or donors[:, 1].max() >= founders
        or not n <= row["available"] <= design.worlds * founders
        or (rank[1:] <= rank[:-1]).any()
        or (actions.sum(1) != n).any()
        or set(row["night"]) != {"++", "--"}
    ):
        raise ValueError("Invalid donor assignment or recipient count")
    e.events(row["day"], n, "sparse", a.d.LIGHT.day)
    scores = {k: torch.tensor(v, dtype=torch.float64) for k, v in row["scores"].items()}
    expected = {
        *levels(PARTS),
        "own",
        "disagreement",
        *(k + "." + m for k in ("pool", "history", "both") for m in ("tv", "absolute")),
    }
    if set(scores) != expected or any(
        x.shape != (TIME,)
        or not x.isfinite().all()
        or x.min() < 0
        or x.max() > 1 + 1e-6
        for x in scores.values()
    ):
        raise ValueError("Invalid replay statistics")
    deltas = contrasts(torch.stack([scores[k] for k in levels(PARTS)]), PARTS)
    scores["pool"] = deltas[("pool",)]
    scores["history"] = deltas[("history",)]
    scores["interaction"] = deltas[("pool", "history")]
    scores["both"] = scores["++"] - scores["--"]
    for k in ("pool", "history", "both"):
        if (scores[k].abs() > scores[k + ".absolute"] + 1e-8).any() or (
            scores[k + ".tv"]
            > torch.minimum(scores["disagreement"], scores[k + ".absolute"]) + 1e-6
        ).any():
            raise ValueError("Absolute or action effect is inconsistent")
    if mode == "direct" and (
        scores["pool.absolute"].any()
        or any(
            scores[k][2:].any()
            for k in ("both.absolute", "history.absolute", "interaction")
        )
    ):
        raise ValueError("The direct gate retained a donor signal")
    values = {
        "replay." + k: [float(x[:12].mean()), *x.tolist()] for k, x in scores.items()
    }
    for label, v in row["night"].items():
        result = e.inspect_night(v, torch.ones(n), 1, "sparse")
        for k in ("weight", "net", "gain", "harm", "effort", "influence"):
            values["active." + label + "." + k] = [
                result["all"][k],
                *[b[k] for b in result["blocks"]],
            ]
    return values


def summarize(fits, *, repeats=32768):
    if set(fits) != set(a.SEEDS) or any(
        set(fit) != set(a.MODES) for fit in fits.values()
    ):
        raise ValueError("Need each motor and each gate")
    data = {}
    for mode in a.MODES:
        for k in fits[a.SEEDS[0]][mode]:
            data[mode + "." + k] = torch.tensor(
                [fits[s][mode][k] for s in a.SEEDS[1:]], dtype=torch.float64
            )
        for metric in ("weight", "net", "gain", "harm", "effort", "influence"):
            prefix = mode + ".active."
            data[prefix + "difference." + metric] = (
                data[prefix + "++." + metric] - data[prefix + "--." + metric]
            )
    return {
        "seeds": list(a.SEEDS),
        "fits": {str(s): v for s, v in fits.items()},
        "means": {k: v.mean(0).tolist() for k, v in data.items()},
        "intervals": paired_curves(data, seed=BOOT, repeats=repeats),
    }


def study(
    out,
    gates=e.GATES,
    device="cpu",
    *,
    seeds=a.SEEDS,
    root=a.d.t.ROOT,
    design=DEFAULT,
    fit=a.DEFAULT,
    audit=False,
    reproduce=False,
    resume=False,
):
    if (
        not seeds
        or set(seeds) - set(a.SEEDS)
        or len(seeds) != len(set(seeds))
        or sum((audit, reproduce, resume)) > 1
    ):
        raise ValueError("Use distinct starting motors and one run mode")
    fits = {}
    for seed in seeds:
        models, hashes = e.load_gates(
            gates, seed, root, fit, "cpu" if audit else device
        )
        fits[seed] = {}
        reference = None
        for mode, brain in models.items():
            start = monotonic()
            path = out / f"{mode}-{seed}.json.gz"
            meta = {
                "seed": seed,
                "mode": mode,
                "design": asdict(design),
                "gates": hashes,
                "parts": {k: list(v) for k, v in PARTS.items()},
                "block": e.BLOCK,
                "counts": list(e.COUNTS),
                "moments": list(e.MOMENTS),
            }
            reuse = audit or reproduce or (resume and path.exists())
            if reuse:
                data = load(path)
                if data["settings"] != meta:
                    raise ValueError("Gate or schedule changed")
            if not reuse or reproduce:
                raw = measure(brain, seed, design)
                if reproduce and raw != data["results"]:
                    raise ValueError("Private transfer replay differs")
                data = {
                    "settings": meta,
                    "device": str(device),
                    "torch": str(torch.__version__),
                    "results": raw,
                }
            row = data["results"]
            stats = inspect(row, mode, design)
            info = [row[k] for k in ("available", "donors", "day")]
            if reference is not None and reference != info:
                raise ValueError("Unmatched recipient lives or donors")
            reference = info
            if not reuse:
                save(path, data)
            fits[seed][mode] = stats
            print(
                seed,
                mode,
                *(
                    f"{k}={stats['replay.' + k][0]:.5f}"
                    for k in ("pool", "history", "both", "both.tv")
                ),
                "net",
                round(stats["active.++.net"][0] - stats["active.--.net"][0], 5),
                "seconds",
                round(monotonic() - start, 1),
                flush=True,
            )
    if tuple(seeds) == a.SEEDS and design == DEFAULT and fit == a.DEFAULT:
        path = out / "summary.json"
        result = summarize(fits)
        if audit or reproduce:
            if load(path) != result:
                raise ValueError("Summary differs")
        else:
            save(path, result)
    return fits


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=a.d.t.ROOT)
    parser.add_argument("--out", type=Path, default=Path("runs/arbitration-memory"))
    parser.add_argument("--gates", type=Path, default=e.GATES)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seeds", type=int, nargs="+", default=a.SEEDS)
    action = parser.add_mutually_exclusive_group()
    for name in ("resume", "audit", "reproduce"):
        action.add_argument("--" + name, action="store_true")
    torch.set_num_threads(2)
    study(**vars(parser.parse_args()))
