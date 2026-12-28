"""Compare neural regulation to constant forgetting, twin replay and sensory blocks."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from time import monotonic

import torch

from alife.analysis.estimates import paired_estimate
from alife.core import RandomStream
from alife.experiments import consolidation as train
from alife.experiments.archive import load, save
from alife.experiments.motor_course import Isolated
from alife.experiments.motor_learning import Habitat

FIXED = (1.0, 0.999, 0.998, 0.996, 0.994, 0.992, 0.99, 0.985, 0.98, 0.96, 0.94)
SCENARIOS = ("stable", "turned", "quarter", "frequent", "slower")
BLOCKS = ("field", "change", "prediction", "all")
PAIRED = ("stable", "turned")
REPLAYS = ("wrong_stable", "wrong_turned", "delay", "early", "donor")
CURVES = ("net", "retention", "drive0", "drive1", "pool0", "pool1")
BOOT = 119167


@dataclass(frozen=True)
class Test:
    worlds: int = 2048
    window: int = 80
    response: int = 32
    seed: int = 119151

    def __post_init__(self):
        if (
            self.worlds < 2
            or not 0 < self.window <= 80
            or not 0 < self.response < 4 * self.window
        ):
            raise ValueError("Use paired lives and a valid response window")

    @property
    def mid(self):
        return 4 * self.window

    @property
    def steps(self):
        return 2 * self.mid


def plans(cfg, device):
    standard = Isolated(Habitat(), device)
    slow = Isolated(Habitat(speed=0.075), device)
    life, draws = standard.batch(cfg.worlds, cfg.steps, cfg.seed, 0)
    base = torch.zeros_like(life.turns)
    repeated = (
        RandomStream(cfg.seed, device, "multiple").uniform(*draws.shape) < 1 / 128
    )
    repeated[0] = False
    cases = {}
    for name, angle in (
        ("stable", 0),
        ("turned", 4),
        ("quarter", 2),
        ("frequent", 0),
        ("slower", 4),
    ):
        tape = base.clone()
        tape[cfg.mid] = angle
        if name == "frequent":
            tape = repeated.long() * 4
        cases[name] = (
            slow if name == "slower" else standard,
            replace(life, turns=tape),
            draws,
        )
    return cases


def pack(h, cfg, *, detailed=True):
    """Retain independent world means and time courses for checking timing."""
    net = h.net[..., 0].double()
    keep = h.signals["retention"][..., 0].double()
    mid = cfg.mid
    packet = {
        "before": net[:mid].mean(0).tolist(),
        "after": net[mid:].mean(0).tolist(),
        "last": net[-cfg.window :].mean(0).tolist(),
        "net": net.mean(1).tolist(),
    }
    if detailed:
        packet.update(
            response=keep[mid + 1 : mid + 1 + cfg.response].mean(0).tolist(),
            retention=keep.mean(1).tolist(),
        )
        for k in ("drive", "pool"):
            for i, values in enumerate(
                h.signals[k][:, :, 0].double().mean(1).unbind(1)
            ):
                packet[f"{k}{i}"] = values.tolist()
    return packet


def run(brain, case, **kwargs):
    course, life, draws = case
    return course.run(brain, life, draws, **kwargs)


@torch.inference_mode()
def fixed(cases, cfg, level):
    brain = train.initialize("leaky", 0).to(cases["stable"][2].device)
    override = torch.full_like(cases["stable"][2], level)
    return {
        k: pack(run(brain, case, override=override), cfg, detailed=False)
        for k, case in cases.items()
    }


def verify_identity(a, b):
    for k in ("net", "motor", "signals", "memory", "position", "stock", "energy"):
        torch.testing.assert_close(getattr(a, k), getattr(b, k), rtol=0, atol=0)


@torch.inference_mode()
def measurements(brain, cases, cfg):
    records, tapes = {}, {}
    for k, case in cases.items():
        h = run(brain, case)
        records[k] = pack(h, cfg)
        if k in (*PAIRED, "frequent"):
            tapes[k] = h.signals["retention"]
        if k in PAIRED:
            verify_identity(h, run(brain, case, override=tapes[k]))
        del h
    a, b = tapes["stable"], tapes["turned"]
    delayed = torch.cat([b[: cfg.mid], b[cfg.mid :].roll(cfg.window, 0)], 0)
    for name, target, tape, window in (
        ("wrong_stable", "stable", b, None),
        ("wrong_turned", "turned", a, None),
        ("delay", "turned", delayed, None),
        ("early", "turned", a, (cfg.mid + 1, cfg.mid + 1 + cfg.response)),
        ("donor", "frequent", tapes["frequent"].roll(1, 1), None),
    ):
        records[name] = pack(
            run(brain, cases[target], override=tape, window=window), cfg
        )
    for k in PAIRED:
        for part in BLOCKS:
            records[k + "-no-" + part] = pack(run(brain, cases[k], block=part), cfg)
    return records


def read_outcome(item, cfg, *, detailed):
    def array(key, n, low, high):
        x = torch.tensor(item[key], dtype=torch.float64)
        if (
            x.shape != (n,)
            or not torch.isfinite(x).all()
            or x.min() < low - 1e-7
            or x.max() > high + 1e-7
        ):
            raise ValueError("Invalid measurement of " + key)
        return x

    def close(a, b):
        if not torch.allclose(a, b, atol=1e-10, rtol=0):
            raise ValueError("Time and world averages disagree")

    net = array("net", cfg.steps, -0.029, 0.04)
    x = {k: array(k, cfg.worlds, -0.029, 0.04) for k in ("before", "after", "last")}
    for k, section in zip(
        x, (net[: cfg.mid], net[cfg.mid :], net[-cfg.window :]), strict=True
    ):
        close(x[k].mean(), section.mean())
    result = {
        "life": float(net.mean()),
        **{k: float(v.mean()) for k, v in x.items()},
        "positive": float((x["last"] > 0).double().mean()),
        "windows": net.view(8, cfg.window).mean(1).tolist(),
    }
    if detailed:
        y = {
            k: array(k, cfg.steps, 0.75 if k == "retention" else 0, 1)
            for k in CURVES[1:]
        }
        times = slice(cfg.mid + 1, cfg.mid + 1 + cfg.response)
        response = array("response", cfg.worlds, 0.75, 1)
        close(response.mean(), y["retention"][times].mean())
        result["response"] = float(response.mean())
        for k, values in y.items():
            result[k] = values.view(8, cfg.window).mean(1).tolist()
    return result


def reduce(data, cfg, *, detailed):
    keys = set(SCENARIOS)
    if detailed:
        keys.update(REPLAYS)
        keys.update(k + "-no-" + b for k in PAIRED for b in BLOCKS)
    if set(data) != keys:
        raise ValueError("Missing regulation intervention")
    result = {k: read_outcome(item, cfg, detailed=detailed) for k, item in data.items()}
    for key in ("turned", "quarter"):
        if data[key]["before"] != data["stable"]["before"]:
            raise ValueError("A branch diverged before the intervention")
    if detailed:
        mid = cfg.mid
        left = data["stable"]["retention"]
        right = data["turned"]["retention"]
        if left[: mid + 1] != right[: mid + 1]:
            raise ValueError("A motor change leaked into the gate")
        for out, expected in (
            ("wrong_stable", right),
            ("wrong_turned", left),
            ("delay", right[:mid] + right[-cfg.window :] + right[mid : -cfg.window]),
            ("donor", data["frequent"]["retention"]),
        ):
            if data[out]["retention"] != expected:
                raise ValueError("Replay has different retention readings")
        early = slice(mid + 1, mid + 1 + cfg.response)
        if data["early"]["retention"][early] != left[early]:
            raise ValueError("Early intervention at wrong time")
        for b in BLOCKS:
            if data["stable-no-" + b]["before"] != data["turned-no-" + b]["before"]:
                raise ValueError("Mismatched blocked trials")
    result["mixture"] = sum(result[k]["after"] for k in PAIRED) / 2
    return result


def contrasts(row, reference):
    def diff(a, b, metric="after"):
        return row[a][metric] - row[b][metric]

    result = {
        "vs_best": row["mixture"] - max(x["mixture"] for x in reference.values()),
        "vs_99": row["mixture"] - reference["0.99"]["mixture"],
        "stable_vs_replay": diff("stable", "wrong_stable"),
        "turned_vs_replay": diff("turned", "wrong_turned"),
        "turned_vs_delay": diff("turned", "delay"),
        "turned_vs_early": diff("turned", "early"),
        "frequent_vs_donor": diff("frequent", "donor", "life"),
        "drop": diff("stable", "turned", "response"),
    }
    for k in SCENARIOS:
        metric = "life" if k == "frequent" else "after"
        result[k + "_vs_best"] = row[k][metric] - max(
            x[k][metric] for x in reference.values()
        )
    for k in PAIRED:
        for part in BLOCKS:
            result[k + "_vs_no_" + part] = diff(k, k + "-no-" + part)
    return result


def summarize(records, reference, seeds):
    def effect(v):
        return paired_estimate(v, seed=BOOT)

    groups = {}
    for kind, rows in records.items():
        if [r["seed"] for r in rows] != list(seeds):
            raise ValueError("Incomplete or unpaired fits")
        metrics = [contrasts(r, reference) for r in rows]
        groups[kind] = {
            "records": rows,
            "effects": {k: effect([x[k] for x in metrics]) for k in metrics[0]},
        }
    paired = {}
    for competitor in ("direct", "fitted"):
        paired["leaky_minus_" + competitor] = effect(
            [
                a["mixture"] - b["mixture"]
                for a, b in zip(records["leaky"], records[competitor], strict=True)
            ]
        )
    return {"fixed": reference, "groups": groups, "paired": paired}


def study(
    root,
    out,
    device,
    *,
    verify=False,
    resume=False,
    cfg=Test(),
    fit=None,
    seeds=train.SEEDS,
):
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("Use distinct training seeds")
    start = monotonic()
    fit = fit or train.Fit()
    cases = None if verify else plans(cfg, device)
    reference = {}
    records = {kind: [] for kind in train.KINDS}

    def collect(name, meta, brain=None):
        path = out / f"{name}.json.gz"
        cached = verify or (resume and path.exists())
        if cached:
            packet = load(path)
        else:
            data = (
                measurements(brain, cases, cfg)
                if brain is not None
                else fixed(cases, cfg, meta["level"])
            )
            packet = {
                "test": asdict(cfg),
                "source": meta,
                "values": data,
                "device": str(device),
                "torch": str(torch.__version__),
            }
        if packet["test"] != asdict(cfg) or packet["source"] != meta:
            raise ValueError("Unexpected trial settings or controller")
        result = reduce(packet["values"], cfg, detailed=brain is not None)
        if not cached:
            save(path, packet)
        print(
            name,
            round(result["mixture"], 6),
            "seconds",
            round(monotonic() - start, 1),
            flush=True,
        )
        return result

    for level in FIXED:
        reference[str(level)] = collect(f"fixed-{level}", {"level": level})
    for seed in seeds:
        for kind in train.KINDS:
            name = f"{kind}-{seed}"
            brain, info = train.read(
                root / f"{name}.json.gz", device, expected=(kind, seed, fit)
            )
            records[kind].append({"seed": seed, **collect(name, info, brain)})
    summary = summarize(records, reference, seeds)
    path = out / "summary.json"
    if verify:
        if summary != load(path):
            raise ValueError("Published estimates differ from the measurement archive")
    else:
        save(path, summary)
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("runs/consolidation"))
    p.add_argument("--out", type=Path, default=Path("runs/consolidation-eval"))
    p.add_argument("--device", default="cpu")
    p.add_argument("--seeds", type=int, nargs="+", default=train.SEEDS)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--audit", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(2)
    study(
        args.root,
        args.out,
        args.device,
        verify=args.audit,
        resume=args.resume,
        seeds=args.seeds,
    )
