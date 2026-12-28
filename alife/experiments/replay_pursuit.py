"""Disentangle early motion from retained history by crossing reports and paths."""

from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path
from time import monotonic

import torch

from alife.analysis.estimates import paired_estimate
from alife.experiments import evaluate_pursuer as main
from alife.experiments import pursuer as chase
from alife.experiments.archive import load, save
from alife.spatial import normalize

SPEEDS = (0.085, 0.125)
DELAYS = (6, 12, 18, 24)
BRANCHES = ("accurate", "opposite")
TEST_SEED = 114137


class EarlyPath:
    def __init__(self, cfg):
        self.cfg = cfg
        self.moves = []
        self.physical = []
        self.geometry = {}

    def __call__(self, state, step):
        if state.tick > chase.FIRST + self.cfg.recovery:
            return
        self.moves.append(step.records[chase.FOCAL].actions["motor"])
        # Check both physical trajectories, including velocities, energy and
        # pump recovery. Do not require private neural states to agree.
        self.physical.append({k: v.body for k, v in step.state.groups.items()})
        if state.tick == chase.FIRST + self.cfg.recovery:
            a = step.state.groups[chase.FOCAL].body
            b = step.state.groups[chase.OTHER].body
            separation = self.cfg.habitat().box.displacement(
                a["position"] - b["position"]
            )
            heading = normalize(b["velocity"])
            self.geometry = {
                "gap": separation.norm(dim=-1)[:, 0].tolist(),
                "alignment": (normalize(separation) * heading).sum(-1)[:, 0].tolist(),
                "commands": torch.stack(self.moves)[:, :, 0].T.tolist(),
            }


def play(sim, cfg, state, report, commands=None):
    trace = EarlyPath(cfg)
    result = chase.follow(sim, cfg, state, report, commands=commands, observe=trace)
    return result, trace


@torch.inference_mode()
def cross(model, senses, cfg, device="cpu", *, self_check=True):
    sim = chase.build(model, senses, cfg).to(device)
    state = chase.expose(sim, cfg)
    data = {}
    for source in BRANCHES:
        original, path = play(sim, cfg, state, source)
        tests = {source: original}
        if cfg.recovery == 12:
            commands = torch.stack(path.moves)
            for report in BRANCHES:
                if source == report and not self_check:
                    continue
                trial, replay = play(sim, cfg, state, report, commands)
                torch.testing.assert_close(
                    path.physical, replay.physical, atol=0, rtol=0
                )
                if source == report:
                    torch.testing.assert_close(original, trial, atol=0, rtol=0)
                else:
                    tests[report] = trial
        data[source] = {
            "path": path.geometry,
            "outcomes": {
                k: {m: v.tolist() for m, v in r.items()} for k, r in tests.items()
            },
        }
    return data


def measure(data, cfg):
    if set(data) != set(BRANCHES):
        raise ValueError("Missing command sequence")
    values = {}
    paths = {}
    for source, row in data.items():
        desired = BRANCHES if cfg.recovery == 12 else (source,)
        if set(row["outcomes"]) != set(desired):
            raise ValueError("Incomplete report and path crossing")
        trace = row["path"]
        commands = torch.tensor(trace["commands"])
        gap = torch.tensor(trace["gap"], dtype=torch.float64)
        alignment = torch.tensor(trace["alignment"], dtype=torch.float64)
        if (
            commands.shape != (cfg.worlds, cfg.recovery)
            or commands.dtype != torch.long
            or commands.min() < 0
            or commands.max() > 8
            or any(
                x.shape != (cfg.worlds,) or not x.isfinite().all()
                for x in (gap, alignment)
            )
            or gap.min() < 0
            or gap.max() > cfg.side / (2**0.5) + 1e-6
            or alignment.abs().max() > 1.000001
        ):
            raise ValueError("Invalid recovery path")
        paths[source] = {"gap": float(gap.mean()), "alignment": float(alignment.mean())}
        values[source] = {}
        for report, outcomes in row["outcomes"].items():
            result = main.measure(outcomes, cfg)
            t = torch.tensor(outcomes["next"])
            first = chase.FIRST + cfg.recovery + 1
            if ((gap <= 0.2 - 1e-6) & t.ne(first)).any():
                raise ValueError("Missed contact at recovery")
            result["immediate"] = float(t.eq(first).double().mean())
            result["later"] = float((t.gt(first) & t.lt(cfg.steps)).double().mean())
            values[source][report] = result
    result = {"paths": paths, "values": values}
    true, false = BRANCHES

    def time(source, report):
        return values[source][report]["life"]

    total = time(true, true) - time(false, false)
    result["total"] = total
    if cfg.recovery == 12:
        d = time(true, false) - time(false, true)
        result["motion"] = (total + d) / 2
        result["retained"] = (total - d) / 2
        result["interaction"] = (
            time(true, true)
            - time(true, false)
            - time(false, true)
            + time(false, false)
        )
        for v in values.values():
            if v[true]["approach"] != v[false]["approach"]:
                raise ValueError("Matched movements gave different early propulsion")
    return result


def cases(worlds):
    for speed in SPEEDS:
        for delay in DELAYS:
            yield chase.Encounter(
                speed=speed, turn=0.5, worlds=worlds, recovery=delay, seed=TEST_SEED
            )


def compact(items):
    out = {}
    for family in dict.fromkeys(i["family"] for i in items):
        group = [i["cases"] for i in items if i["family"] == family]
        keys = {}
        for name in group[0]:
            block = [r[name] for r in group]

            def avg(data):
                if isinstance(data[0], dict):
                    return {k: avg([d[k] for d in data]) for k in data[0]}
                return sum(data) / len(data)

            effects = {
                k: paired_estimate([r[k] for r in block], seed=114157)
                for k in ("motion", "retained", "interaction", "total")
                if k in block[0]
            }
            keys[name] = {"mean": avg(block), "effects": effects}
        out[family] = keys
    return out


def study(
    root,
    out,
    device="cpu",
    *,
    families=tuple(main.FAMILIES),
    worlds=512,
    resume=False,
    audit=False,
):
    if audit:
        meta = load(out / "summary.json")
        families = meta["families"]
        worlds = meta["worlds"]
    if not families or len(set(families)) != len(families):
        raise ValueError("Check for missing or repeated families")
    reports = []
    clock = monotonic()
    for family in families:
        for seed in main.FAMILIES[family]:
            folder = out / f"{family}-{seed}"
            results = {}
            model = None
            for cfg in cases(worlds):
                name = f"{cfg.speed:g}-{cfg.recovery}"
                path = folder / f"{name}.json.gz"
                cached = audit or (resume and path.exists())
                if cached:
                    packet = load(path)
                else:
                    if model is None:
                        model, senses = main.policy(root, family, seed, device)
                    packet = {
                        "family": family,
                        "seed": seed,
                        "cfg": asdict(cfg),
                        "device": str(device),
                        "torch": str(torch.__version__),
                        "data": cross(model, senses, cfg, device),
                    }
                if (packet["family"], packet["seed"], packet["cfg"]) != (
                    family,
                    seed,
                    asdict(cfg),
                ):
                    raise ValueError("Mismatched pursuit replay metadata")
                results[name] = measure(packet["data"], cfg)
                if not cached:
                    save(path, packet)
            reports.append({"family": family, "seed": seed, "cases": results})
            print(
                family,
                seed,
                *[
                    round(results[f"{speed:g}-12"][m], 3)
                    for speed in SPEEDS
                    for m in ("motion", "retained", "total")
                ],
                "s",
                round(monotonic() - clock, 1),
                flush=True,
            )
    result = {
        "families": list(families),
        "worlds": worlds,
        "records": reports,
        "summary": compact(reports),
    }
    if audit:
        if result != meta:
            raise ValueError("Mismatch between archived paths and reported effects")
    else:
        save(out / "summary.json", result)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("results"))
    p.add_argument("--out", type=Path, default=Path("runs/replay-pursuit"))
    p.add_argument("--device", default="cpu")
    p.add_argument("--worlds", type=int, default=512)
    p.add_argument(
        "--families", nargs="+", choices=main.FAMILIES, default=tuple(main.FAMILIES)
    )
    p.add_argument("--audit", action="store_true")
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(2)
    summary = study(
        args.root,
        args.out,
        args.device,
        families=args.families,
        worlds=args.worlds,
        resume=args.resume,
        audit=args.audit,
    )
    print("Verified", len(summary["records"]), "controllers.")
