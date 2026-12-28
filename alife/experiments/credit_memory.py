"""Recurrent influence of a sensory frame and the value of a small imitation."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from hashlib import sha256
from pathlib import Path
from time import monotonic

import torch

from alife.analysis.estimates import paired_estimate
from alife.analysis.impulses import record, replace_once
from alife.experiments.archive import load, save
from alife.experiments.credit import Adaptive
from alife.experiments.credit_course import Course
from alife.experiments.train_credit import SEEDS, Fit, read

LAGS = (0, 1, 2, 3, 4, 8, 16)
CHANNELS = {
    "stock": ((0,), (0,)),
    "scent": ((1,), (1,)),
    "optics": ((2, 3), ()),
    "motion": ((4, 5), ()),
    "touch": ((6,), ()),
    "reserve": ((), (2,)),
    "prediction": ((), (3,)),
    "commands": ((), (4, 5)),
}
KINDS = ("leaky", "direct")
RULES = ("touch", "active", "table", "majority")
SCENES = ("home", "inertia")
BOOT = 133031
TRAINING = Fit()


@dataclass(frozen=True)
class Study:
    worlds: int = 128
    steps: int = 128
    seed: int = 133001
    test_seed: int = 133019
    inertia: float = 0.55

    def __post_init__(self):
        if (
            self.worlds < 2
            or self.steps < max(LAGS) + 2
            or self.seed == self.test_seed
            or not 0 < self.inertia < 1
        ):
            raise ValueError(
                "Use several worlds, sufficient temporal context and a new test seed"
            )


@dataclass(frozen=True)
class Log:
    local: torch.Tensor
    context: torch.Tensor
    frame: torch.Tensor
    pool: torch.Tensor
    proposal: torch.Tensor


@torch.inference_mode()
def run(course, brain, cfg, *, test=False, observe=True):
    """Copy only local data flowing through the module in the ordinary run."""
    seed = cfg.test_seed if test else cfg.seed
    size = 2 if test else 1
    life, draws = course.batch(size * cfg.worlds, size * cfg.steps, seed)
    data = []

    def capture(_, inputs, output):
        signals = output[2]
        data.append(
            (
                inputs[0],
                inputs[1],
                signals["embedding"],
                signals["pool"],
                signals["proposed"][..., 1] / 3,
            )
        )

    hook = brain.gate.register_forward_hook(capture) if observe else None
    try:
        h = course.run(brain, life, draws)
    finally:
        if hook is not None:
            hook.remove()
    samples = (
        Log(*(torch.stack(x) for x in zip(*data, strict=True))) if observe else None
    )
    return h.net.mean(-1), samples


def address(local, used, change):
    """One bit per current touch, previous pump activation and positive delta."""
    return (
        4 * local[..., 6].gt(0).any(-1).long()
        + 2 * used.gt(0).long()
        + change.gt(0).long()
    )


def bins(log):
    return address(log.local[1:], log.context[1:, ..., 5], log.context[1:, ..., 2])


def estimate(log):
    code = bins(log)
    p = log.proposal[1:].double()
    counts = []
    values = []
    default = p.mean()
    for i in range(8):
        take = code == i
        n = take.sum()
        counts.append(n)
        values.append(torch.where(n == 0, default, (p * take).sum() / n.clamp_min(1)))
    return torch.stack(counts), torch.stack(values).float()


def alternatives(table):
    k = torch.arange(8, device=table.device)
    return {
        "touch": (k >= 4).float(),
        "active": (k >= 6).float(),
        "table": table,
        "majority": table.gt(0.5).float(),
    }


class SmallRule(Adaptive):
    """A fixed table instead of neural control. All choices remain private."""

    def __init__(self, table):
        super().__init__("leaky", stochastic=True, budgeted=True)
        if table.shape != (8,) or not ((table >= 0) & (table <= 1)).all():
            raise ValueError("Use eight probabilities")
        self.register_buffer("rates", table.detach().clone())

    def regulate(self, local, center, feedback, memory, *, training, block):
        if training or block is not None:
            raise ValueError("Use fixed rules in evaluation only")
        code = address(local, memory["used"][..., 1], feedback)
        p = self.rates[code]
        gain = 3 * torch.stack((1 - p, p), -1)
        inactive = {k: memory[k] for k in ("phase", "drive", "pool", "history")}
        return gain, inactive, {"proposed": gain}


def independent(x):
    """The next world at the same tick and slot, including wraparound."""
    return x.roll(-1, 1)


@torch.inference_mode()
def sensitivity(brain, log):
    gate = brain.gate
    system = gate.regulator
    frames = log.frame
    n = len(frames) - max(LAGS) - 1
    layout = log.pool[0]
    initial = {
        "phase": torch.zeros_like(layout[..., 0], dtype=torch.long),
        "pool": torch.zeros_like(layout),
        "drive": torch.zeros_like(layout),
        "history": frames.new_zeros(*layout.shape[:-1], system.frames, system.features),
    }
    trace = record(system, initial, frames)
    torch.testing.assert_close(trace.states["pool"][1:], log.pool, rtol=0, atol=1e-6)

    def p(pool):
        return gate.propose(pool)[..., 1] / 3

    torch.testing.assert_close(p(log.pool), log.proposal, atol=1e-6, rtol=0)
    site = log.local[: n + 1]
    context = log.context[: n + 1]
    incoming = independent(site)
    other = independent(context)
    natural = {k: v[1 : n + 1] for k, v in trace.states.items()}

    def proposal(sites, cues):
        x = gate.encode(sites, cues)[0]
        return p(system(x[1:], natural)["pool"])

    base = proposal(site, context)
    torch.testing.assert_close(base, log.proposal[1 : n + 1], atol=3e-6, rtol=0)
    channels = {}
    for label, (outside, inside) in CHANNELS.items():
        x = site.clone()
        y = context.clone()
        if outside:
            x[..., outside] = incoming[..., outside]
        if inside:
            y[..., inside] = other[..., inside]
        channels[label] = float((proposal(x, y) - base).abs().double().mean())
    channels["all"] = float((proposal(incoming, other) - base).abs().double().mean())

    lags = {}
    for response in replace_once(
        system, trace, independent(frames), horizon=max(LAGS), start=1
    ):
        if response.lag not in LAGS:
            continue
        d = p(response.changed["pool"]) - p(response.reference["pool"])
        lags[str(response.lag)] = float(d.abs().double().mean())
    if abs(lags["0"] - channels["all"]) > 3e-6:
        raise ValueError("Frame and receptor substitutions disagree")
    restore = {3: ("pool",)}
    restored = []
    for response in replace_once(
        system, trace, independent(frames), horizon=max(LAGS), start=1, restore=restore
    ):
        if response.lag >= 3:
            restored.append(
                (p(response.reference["pool"]) - p(response.changed["pool"]))
                .abs()
                .max()
            )
    max_error = float(torch.stack(restored).max())
    if max_error > 3e-6:
        raise ValueError("Residual influence after restoring concentrations")
    return {
        "channels": channels,
        "lag": lags,
        "error": max_error,
        "origins": base.numel(),
    }


def outcomes(net, steps):
    return {
        "early": net[:steps].double().mean(0).tolist(),
        "all": net.double().mean(0).tolist(),
    }


@torch.inference_mode()
def collect(brain, cfg, device):
    log = run(Course(brain, device), brain, cfg)[1]
    result = sensitivity(brain, log)
    counts, table = estimate(log)
    result["counts"] = counts.tolist()
    result["table"] = table.tolist()
    trials = {}
    for scene in SCENES:
        inertia = cfg.inertia if scene == "inertia" else 0.0

        def simulate(model, observe, inertia=inertia):
            return run(
                Course(model, device, inertia=inertia),
                model,
                cfg,
                test=True,
                observe=observe,
            )

        net, test = simulate(brain, True)
        data = {brain.kind: outcomes(net, cfg.steps)}
        errors = {}
        if brain.kind == "leaky":
            index = bins(test)
            for key, values in alternatives(table).items():
                errors[key] = float(
                    (values[index] - test.proposal[1:]).abs().double().mean()
                )
                y = simulate(SmallRule(values), False)[0]
                data[key] = outcomes(y, cfg.steps)
        trials[scene] = {"net": data, "error": errors}
    return {**result, "trials": trials}


def outcome_vector(x, cfg):
    y = torch.tensor(x, dtype=torch.float64)
    if y.shape != (2 * cfg.worlds,) or not y.isfinite().all() or y.abs().max() > 0.5:
        raise ValueError("Invalid test world outcomes")
    return y


def verify(data, cfg, kind):
    if data["origins"] != (cfg.steps - 1 - max(LAGS)) * cfg.worlds * 6:
        raise ValueError("Use the same valid origins at all lags")
    if (
        not 0 <= data["error"] <= 3e-6
        or abs(data["channels"]["all"] - data["lag"]["0"]) > 3e-6
    ):
        raise ValueError("Impulse control failed")
    if set(data["channels"]) != {*CHANNELS, "all"} or set(data["lag"]) != {
        str(k) for k in LAGS
    }:
        raise ValueError("Incomplete channel interventions or times")
    counts = data["counts"]
    if (
        len(counts) != 8
        or any(type(n) is not int or n < 0 for n in counts)
        or sum(counts) != (cfg.steps - 1) * cfg.worlds * 6
    ):
        raise ValueError("Incomplete table exposures")
    if len(data["table"]) != 8 or not all(
        0 <= x <= 1
        for x in [*data["table"], *data["channels"].values(), *data["lag"].values()]
    ):
        raise ValueError("Invalid probability")
    for scene in SCENES:
        trial = data["trials"][scene]
        required = set(RULES) if kind == "leaky" else set()
        if set(trial["net"]) != {kind, *required} or set(trial["error"]) != required:
            raise ValueError("Missing rule")
        if any(not 0 <= v <= 1 for v in trial["error"].values()):
            raise ValueError("Invalid prediction error")
        for branch in trial["net"].values():
            for interval in ("early", "all"):
                outcome_vector(branch[interval], cfg)


def evaluate(root, out, cfg, fit, seed, kind, device, *, resume, audit):
    path = root / f"{kind}-{seed}.json.gz"
    brain, _ = read(path, device, expected=(kind, seed, fit))
    settings = {
        "source": sha256(path.read_bytes()).hexdigest(),
        "kind": kind,
        "seed": seed,
        "config": asdict(cfg),
    }
    result = out / path.name
    cached = audit or (resume and result.exists())
    if cached:
        packet = load(result)
        if packet["settings"] != settings:
            raise ValueError("Wrong fitted regulator or temporal settings")
    else:
        packet = {
            "settings": settings,
            "device": str(device),
            "torch": str(torch.__version__),
            "data": collect(brain, cfg, device),
        }
    data = packet["data"]
    verify(data, cfg, kind)
    if not cached:
        save(result, packet)
    return data


def summarize(records, seeds, cfg):
    result = {"seeds": list(seeds), "mechanism": {}, "trials": {}}
    for kind in KINDS:
        d = [records[seed, kind] for seed in seeds]
        result["mechanism"][kind] = {
            field: {k: [r[field][k] for r in d] for k in d[0][field]}
            for field in ("channels", "lag")
        }
        result["mechanism"][kind].update(
            restore_max=max(r["error"] for r in d),
            table=[r["table"] for r in d],
            counts=[r["counts"] for r in d],
        )
    for scene in SCENES:
        trial = {
            "errors": {
                k: [records[s, "leaky"]["trials"][scene]["error"][k] for s in seeds]
                for k in RULES
            }
        }
        for interval in ("early", "all"):
            means = {}
            for name in (*KINDS, *RULES):
                model = name if name in KINDS else "leaky"
                values = [
                    records[s, model]["trials"][scene]["net"][name][interval]
                    for s in seeds
                ]
                means[name] = torch.stack(
                    [outcome_vector(v, cfg).mean() for v in values]
                )
            trial[interval] = {
                "means": {k: v.tolist() for k, v in means.items()},
                "replacement": {
                    k: paired_estimate(v - means["leaky"], seed=BOOT)
                    for k, v in means.items()
                    if k != "leaky"
                },
            }
        result["trials"][scene] = trial
    return result


def study(
    root,
    out,
    device,
    *,
    cfg=Study(),
    fit=TRAINING,
    seeds=SEEDS,
    resume=False,
    audit=False,
    partial=False,
):
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("Each fit counts once")
    start = monotonic()
    records = {}
    for seed in seeds:
        for kind in KINDS:
            data = evaluate(
                root, out, cfg, fit, seed, kind, device, resume=resume, audit=audit
            )
            print(
                kind,
                seed,
                "lag 0, 3 and 16",
                *[round(data["lag"][str(t)], 6) for t in (0, 3, 16)],
                "sec",
                round(monotonic() - start, 1),
                flush=True,
            )
            records[seed, kind] = data
    if partial:
        return
    summary = summarize(records, seeds, cfg)
    target = out / "summary.json"
    if audit:
        if load(target) != summary:
            raise ValueError("Temporal analysis does not match the independent runs")
    else:
        save(target, summary)
    for scene, trial in summary["trials"].items():
        print(
            scene,
            "replacing with table",
            *[
                round(trial[w]["replacement"]["table"]["mean"], 7)
                for w in ("early", "all")
            ],
        )
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("results/credit/policies"))
    p.add_argument("--out", type=Path, default=Path("runs/credit-memory"))
    p.add_argument("--device", default="cpu")
    p.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    p.add_argument("--partial", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--audit", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(2)
    study(
        args.root,
        args.out,
        args.device,
        seeds=args.seeds,
        resume=args.resume,
        audit=args.audit,
        partial=args.partial,
    )
