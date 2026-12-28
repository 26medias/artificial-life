"""Exchange a private neural trace and a body's own physical scent at intake."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from alife.experiments.archive import load, save
from alife.experiments.evaluate_origin import BITS, expose, factorial, outcomes
from alife.experiments.origin import SEEDS, Design, read
from alife.learning.signaling import ClearingCourse

QUERIES = (
    "intact",
    "switch_private",
    "switch_scent",
    "switch_both",
    "zero_private",
    "zero_scent",
    "switch_sequence",
    "silent_sequence",
)


def twist(x):
    return x.roll(len(x) // 2, 0)


def intake(model, state, genes, obs, plan):
    move = model(obs, {"activity": state}, genes, None).actions["port"]
    chosen = obs["sites"].gather(-1, move.unsqueeze(-1)).squeeze(-1)
    return ((chosen == plan.effect) & plan.first.ne(0)).any(1)


@torch.no_grad()
def one_batch(policy, course, genomes):
    n, slots = genomes["afferent"].shape[:2]
    pairs = slots // 2
    plan = factorial(n * pairs)
    genes = expose(genomes)
    trial = course.run(
        policy, plan, None, inherited=genes, isolated=True, diagnostics=True
    )
    final = {k: x[-1] for k, x in trial.measurements.items()}
    for key, x in final.items():
        if key != "scent":
            torch.testing.assert_close(x, twist(x), atol=0, rtol=0)
    private = trial.signals["activity"][-2]
    scent = final["scent"]

    def choice(activity, reading):
        return intake(policy, activity, genes, {**final, "scent": reading}, plan)

    def replay(op):
        state = policy.initial(plan.layout, genes)
        for t in range(course.cfg.decision):
            obs = {k: v[t] for k, v in trial.measurements.items()}
            state = policy(
                {**obs, "scent": op(obs["scent"])}, state, genes, None
            ).memory
        return choice(state["activity"], op(scent))

    base = choice(private, scent)
    torch.testing.assert_close(replay(lambda x: x), base)
    choices = {
        "intact": base,
        "switch_private": choice(twist(private), scent),
        "switch_scent": choice(private, twist(scent)),
        "switch_both": choice(twist(private), twist(scent)),
        "zero_private": choice(torch.zeros_like(private), scent),
        "zero_scent": choice(private, torch.zeros_like(scent)),
        "switch_sequence": replay(twist),
        "silent_sequence": replay(torch.zeros_like),
    }
    decisions = {
        k: v.reshape(len(BITS), n, pairs).permute(1, 0, 2) for k, v in choices.items()
    }
    torch.testing.assert_close(
        decisions["intact"].long(), outcomes(trial, plan, n, pairs) % 2
    )
    return decisions


def probe(policy, cfg, genomes, chunk=2):
    course = ClearingCourse(cfg, "cpu")
    n = len(genomes["afferent"])
    if chunk < 1:
        raise ValueError("Use positive chunks")
    blocks = [
        one_batch(policy, course, {k: x[i : i + chunk] for k, x in genomes.items()})
        for i in range(0, n, chunk)
    ]
    return {k: torch.cat([r[k] for r in blocks]) for k in QUERIES}


def metrics(actions):
    if set(actions) != set(QUERIES):
        raise ValueError("Missing intervention")
    for left, right in (("intact", "switch_both"), ("switch_private", "switch_scent")):
        if not torch.equal(actions[left], ~actions[right].roll(len(BITS) // 2, 1)):
            raise ValueError(
                "Swapping all sensory differences did not recover the twin choice"
            )
    result = {k: x.double().mean((1, 2)) for k, x in actions.items()}
    for name in ("private", "scent"):
        # Average the correct vs opposite level over both settings of the other.
        other = "scent" if name == "private" else "private"
        result[name + "_effect"] = 0.5 * (
            result["intact"]
            - result["switch_" + name]
            + result["switch_" + other]
            - result["switch_both"]
        )
    torch.testing.assert_close(
        result["scent_effect"] + result["private_effect"],
        result["intact"] - result["switch_both"],
    )
    result["sequence_effect"] = result["intact"] - result["switch_sequence"]
    return {k: v.tolist() for k, v in result.items()}


def pack(actions):
    return sum(actions[k].to(torch.int32) * (2**i) for i, k in enumerate(QUERIES))


def unpack(x):
    if (
        x.ndim != 3
        or x.shape[1] != len(BITS)
        or x.is_floating_point()
        or x.min() < 0
        or x.max() >= 2 ** len(QUERIES)
    ):
        raise ValueError("Invalid packed choices")
    return {name: (x // (2**i) % 2).bool() for i, name in enumerate(QUERIES)}


def aggregate(blocks):
    results = {}
    for name, subset in (
        ("exploratory", blocks[:1]),
        ("held_out", blocks[1:]),
        ("all", blocks),
    ):
        if not subset:
            continue
        result = {}
        for outcome in subset[0]["performance"]:
            values = torch.tensor(
                [r["performance"][outcome] for r in subset], dtype=torch.float64
            ).flatten()
            result[outcome] = {
                "n": len(values),
                "mean": float(values.mean()),
                "median": float(values.quantile(0.5)),
                "min": float(values.min()),
                "max": float(values.max()),
                "positive": int((values > 0).sum()),
            }
        results[name] = result
    return results


def study(root, out, *, seeds=SEEDS, chunk=2):
    if seeds[0] != SEEDS[0]:
        raise ValueError("Include the original exploratory block first")
    blocks = []
    for seed in seeds:
        genes, meta = read(root / f"isolation-{seed}.json.gz")
        if meta["arm"] != "isolation" or meta["seed"] != seed:
            raise ValueError("Unexpected experiment")
        params = Design(**meta["design"])
        cfg, model, _ = params.setup("isolation")
        x = probe(model, cfg, genes, chunk)
        summary = metrics(x)
        save(out / f"{seed}.json.gz", pack(x).tolist())
        blocks.append({"seed": seed, "performance": summary})
        print(
            seed,
            *[round(sum(summary[k]) / params.worlds, 4) for k in QUERIES],
            flush=True,
        )
    save(
        out / "summary.json",
        {
            "order": QUERIES,
            "torch": str(torch.__version__),
            "blocks": blocks,
            "summary": aggregate(blocks),
        },
    )


def audit(out):
    data = load(out / "summary.json")
    if data["order"] != list(QUERIES) or data["summary"] != aggregate(data["blocks"]):
        raise ValueError("Incorrect summary")
    for block in data["blocks"]:
        x = torch.tensor(load(out / f"{block['seed']}.json.gz"))
        if block["performance"] != metrics(unpack(x)):
            raise ValueError("Trial measurements disagree with the report")
    return len(data["blocks"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("runs/origin"))
    p.add_argument("--out", type=Path, default=Path("runs/field-memory"))
    p.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    p.add_argument("--chunk", type=int, default=2)
    p.add_argument("--audit", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(2)
    if not args.audit:
        study(args.root, args.out, seeds=args.seeds, chunk=args.chunk)
    print("Verified", audit(args.out), "blocks.")
