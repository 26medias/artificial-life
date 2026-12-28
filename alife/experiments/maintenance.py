"""Test persistence of a costly learned signal under private reproductive payoffs."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from pathlib import Path
from time import monotonic

import torch

from alife.core import RandomStream
from alife.core.generations import binary_offspring
from alife.experiments.archive import load, save
from alife.experiments.evaluate_signaling import by_role, paired
from alife.experiments.signaling import SEEDS, conditions, read
from alife.learning.signaling import ClearingCourse

SETTING = "shared-1-paid"
SIBLING = (0.0, 0.01, 0.1, 1.0)
CONDITIONS = {
    "paid": (0.008, False, False),
    "free": (0.0, False, False),
    "expensive": (0.08, False, False),
    "isolated": (0.008, True, False),
    "neutral": (0.008, False, True),
}
STARTING = 3.0


@dataclass(frozen=True)
class Design:
    population: int = 512
    replicates: int = 128
    generations: int = 384
    worlds: int = 8192
    seed: int = 946331
    trial_seed: int = 926813

    def __post_init__(self):
        if (
            min(self.population, self.replicates, self.generations, self.worlds) < 1
            or self.population % 2
        ):
            raise ValueError("Expected an even population and positive dimensions")


@torch.no_grad()
def observe(model, design, device="cpu"):
    """Coupling x two gate bits x world x role x (first, last, releases)."""
    cfg, _ = conditions()[SETTING]
    plan, draws = paired(cfg, design.worlds, device, seed=design.trial_seed)
    course = ClearingCourse(cfg, device)
    bodies = plan.first != 0
    table = []
    for isolated in (False, True):
        tests = []
        for x in range(4):
            emit = torch.where(bodies, x // 2, x % 2).bool()
            trial = course.run(model, plan, draws, emit=emit, isolated=isolated)
            touch = trial.events["touch"]
            effect = touch[..., 0] - touch[..., 1]
            releases = trial.events["release"].sum((0, 3))
            data = torch.stack([effect[0], effect[-1], releases], -1)
            torch.testing.assert_close(
                trial.body["balance"], effect[0] + effect[-1] - cfg.cost * releases
            )
            tests.append(by_role(data, plan.first).flatten(0, 1).cpu().to(torch.int8))
        table.append(torch.stack(tests))
    library = torch.stack(table)
    validate(library, design)
    return library


def validate(table, design):
    if table.shape != (2, 4, 2 * design.worlds, 2, 3):
        raise ValueError("Incompatible interaction library")
    a, b, c = table.unbind(-1)
    if not (
        a[..., 0].abs().eq(1).all()
        and not a[..., 1].any()
        and a.eq(a[0, 0]).all()
        and (a[0, 0, : design.worlds, 0] == -a[0, 0, design.worlds :, 0]).all()
        and b.abs().eq(1).all()
    ):
        raise ValueError("Invalid or mismatched contact effects")
    if (
        c.min() < 0
        or c.max() > conditions()[SETTING][0].steps
        or c[:, [0, 1], :, 0].any()
        or c[:, [0, 2], :, 1].any()
    ):
        raise ValueError("Emission from an unavailable actuator")
    # Isolation ensures that a neighbor can do no better than chance across both signs.
    if not b[1, ..., 1].sum(1).eq(0).all():
        raise ValueError("Transmission in isolation")
    for role in (0, 1):
        if not torch.equal(table[1, 0, :, role], table[1, 1 + role, :, role]):
            raise ValueError("Silent subject changed during isolation")
        if not torch.equal(table[1, 2 - role, :, role], table[1, 3, :, role]):
            raise ValueError("Active subject changed during isolation")


def resources(table, price):
    first, last, count = table.unbind(-1)
    return STARTING + first.double() + last - price * count.double()


def returns(bank):
    """Mean personal weight by focal and neighbor type, integrating over both roles."""
    raw = bank.double().mean(1).reshape(2, 2, 2)
    return (raw[:, :, 0] + raw[:, :, 1].T) * 0.5


def advantage(w, r, p):
    one = r * w[1, 1] + (1 - r) * (p * w[1, 1] + (1 - p) * w[1, 0])
    zero = r * w[0, 0] + (1 - r) * (p * w[0, 1] + (1 - p) * w[0, 0])
    return one, zero


def mean_field(w, r, steps):
    trajectory = [0.5]
    for i in range(steps):
        p = trajectory[-1]
        a, b = advantage(w, r if i else 0.0, p)
        trajectory.append(float(p * a / (p * a + (1 - p) * b)))
    return trajectory


def setup(table, design):
    validate(table, design)
    rows = []
    weights = []
    for name, (cost, isolated, equal) in CONDITIONS.items():
        life = resources(table[int(isolated)], cost)
        bank = torch.ones_like(life) if equal else life
        w = returns(bank)
        if not bank.isfinite().all() or bank.min() <= 0:
            raise ValueError("Nonpositive or nonfinite reproductive weights")
        for r in SIBLING:
            a, b = advantage(w, r, 0.5)
            rows.append(
                {
                    "treatment": name,
                    "r": r,
                    "cost": cost,
                    "isolated": isolated,
                    "neutral": equal,
                    "payoffs": returns(life).tolist(),
                    "advantage": float(a - b),
                    "mean_field": mean_field(w, r, design.generations),
                }
            )
            weights.append(bank)
    return rows, torch.stack(weights)


def census(counts, n):
    return {
        "mean": (counts.double().mean(1) / n).tolist(),
        "extinct": counts.eq(0).sum(1).tolist(),
        "fixed": counts.eq(n).sum(1).tolist(),
        "final_sd": float(counts[-1].double().std(unbiased=False) / n),
    }


@torch.no_grad()
def selection(table, design, device="cpu", *, treatments=None):
    """Each generation samples full paired histories, then individual parents."""
    cases, banks = setup(table, design)
    if treatments is not None:
        order = {(row["treatment"], row["r"]): i for i, row in enumerate(cases)}
        if not treatments or any(label not in order for label in treatments):
            raise ValueError("Unknown or empty reproductive condition")
        keep = [order[t] for t in treatments]
        cases, banks = [cases[i] for i in keep], banks[keep]
    k = len(cases)
    w, n = design.replicates, design.population
    r = torch.tensor([x["r"] for x in cases], device=device, dtype=torch.float64)[
        :, None, None
    ]
    # Draw all random tapes on CPU. Share quantiles across fits and conditions.
    rng = RandomStream(design.seed, "cpu", "broods")
    founders = (
        rng.fork("initial").uniform(w, n, dtype=torch.float64).argsort(-1) < n // 2
    )
    gate = founders.to(device)[None].expand(k, w, n)
    cohort = torch.arange(k, device=device)[:, None, None]
    banks = banks.to(device)
    T = design.generations
    history = torch.empty(k, T + 1, w, device=device, dtype=torch.int32)
    history[:, 0] = n // 2
    encounters, parents, siblings = (rng.fork(x) for x in ("life", "parent", "sibling"))
    for t in range(T):
        ix = (
            (encounters.uniform(w, n // 2, dtype=torch.float64) * banks.shape[2])
            .long()
            .to(device)
        )
        q = parents.uniform(w, n, dtype=torch.float64).to(device)
        linked = siblings.uniform(w, n // 2, dtype=torch.float64).to(device) < r
        mode = 2 * gate[..., ::2].long() + gate[..., 1::2].long()
        weights = banks[cohort, mode, ix].flatten(-2)
        share = (weights * gate).sum(-1) / weights.sum(-1)
        gate = binary_offspring(share, q, linked)
        history[:, t + 1] = gate.sum(-1)
    history = history.cpu()
    for row, counts in zip(cases, history, strict=True):
        row.update(census(counts, n))
    return cases, history


def audit(root):
    summary = load(root / "summary.json")
    design = Design(**summary["design"])
    for r in summary["fits"]:
        raw = load(root / f"{r['seed']}.json.gz")
        table = torch.tensor(raw["table"]).movedim(-1, 2)
        if table.is_floating_point():
            raise ValueError("Use integer outcomes")
        cases, _ = setup(table.contiguous(), design)
        history = torch.tensor(raw["counts"])
        n = design.population
        if (
            history.shape != (len(cases), design.generations + 1, design.replicates)
            or history.min() < 0
            or history.max() > n
            or not history[:, 0].eq(n // 2).all()
        ):
            raise ValueError("Bad generation counts")
        fixed = (history[:, :-1] == 0) | (history[:, :-1] == n)
        if ((history[:, 1:] != history[:, :-1]) & fixed).any():
            raise ValueError("A lost trait reappeared without mutation")
        for row, counts in zip(cases, history, strict=True):
            row.update(census(counts, n))
        if cases != r["cases"]:
            raise ValueError("Measurements differ from the history")
    neutral = None
    for row in summary["fits"]:
        subset = [item["mean"] for item in row["cases"] if item["neutral"]]
        if neutral is not None and subset != neutral:
            raise ValueError("Drift controls used different demographic draws")
        neutral = subset
    return len(summary["fits"])


def study(root, out, design, device, *, seeds=SEEDS):
    reports = []
    start = monotonic()
    for seed in seeds:
        model, info = read(root / f"{SETTING}-{seed}.json.gz", device)
        if (info["condition"], info["seed"], info["habitat"]) != (
            SETTING,
            seed,
            asdict(conditions()[SETTING][0]),
        ):
            raise ValueError("Mismatched training condition")
        data = observe(model, design, device)
        rows, counts = selection(data, design, device)
        save(
            out / f"{seed}.json.gz",
            {"table": data.movedim(2, -1).tolist(), "counts": counts.tolist()},
        )
        reports.append({"seed": seed, "cases": rows})
        print(
            seed,
            *[round(row["mean"][-1], 4) for row in rows if row["treatment"] == "paid"],
            "s",
            round(monotonic() - start, 2),
            flush=True,
        )
    save(
        out / "summary.json",
        {
            "design": asdict(design),
            "device": str(device),
            "torch": str(torch.__version__),
            "fits": reports,
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("results/signaling/policies"))
    parser.add_argument("--out", type=Path, default=Path("runs/maintenance"))
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    for key, v in asdict(Design()).items():
        parser.add_argument("--" + key.replace("_", "-"), type=int, default=v)
    parser.add_argument("--audit", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    if not args.audit:
        params = Design(**{k: getattr(args, k) for k in asdict(Design())})
        study(args.root, args.out, params, args.device, seeds=args.seeds)
    print("Verified", audit(args.out), "population experiments.")
