"""Test whether outgoing physical releases affect later choice through a partner."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from alife.analysis.estimates import paired_estimate
from alife.experiments import channels, origin, return_path
from alife.experiments.archive import load, save
from alife.experiments.evaluate_origin import (
    BITS,
    expose,
    factorial,
    messages,
    outcomes,
)
from alife.learning.signaling import ClearingCourse

QUERIES = (
    "intact",
    "opposite",
    "outward",
    "one_way_swap",
    "mute_exposed",
    "mute_neighbor",
    "silent",
)
BOOT_SEED = 110303


def names(cfg):
    return (*QUERIES, *(f"exchange_{t}" for t in range(cfg.steps)))


def check_actor(a, b, mask):
    """For a chosen role compare every action up to and including intake."""
    for k, v in a.decisions.items():
        if not torch.equal(v[:, mask], b.decisions[k][:, mask]):
            raise RuntimeError(
                "Directional replay changed the wrong individual's actions"
            )


@torch.inference_mode()
def block(model, course, genomes):
    n, slots = genomes["afferent"].shape[:2]
    pairs = slots // 2
    plan = factorial(n * pairs)
    genes = expose(genomes)
    cfg = course.cfg
    source = plan.first.ne(0)
    transmit = source.expand(cfg.steps, -1, -1)

    def run(**kw):
        return course.run(
            model, plan, None, inherited=genes, sense_own=False, isolated=False, **kw
        )

    def twin(v):
        return v.roll(len(plan.first) // 2, 1)

    def replay(reference, mask, **kw):
        return run(donors=twin(reference.events["release"]), donor_mask=mask, **kw)

    normal = run()
    self_replay = run(donors=normal.events["release"], donor_mask=transmit)
    torch.testing.assert_close(self_replay.decisions, normal.decisions, rtol=0, atol=0)
    swap = replay(normal, transmit)
    for k, v in swap.decisions.items():
        torch.testing.assert_close(
            v[:, ~source], twin(normal.decisions[k])[:, ~source], rtol=0, atol=0
        )
    incoming = replay(normal, ~transmit)
    check_actor(swap, incoming, source)
    outward = run(receive_external=~source)
    one_way_swap = replay(outward, transmit, receive_external=~source)
    check_actor(outward, one_way_swap, source)
    # Neither individual can smell itself. If the return is blocked, preventing
    # just its own actual emissions cannot change its intake, only its cost.
    for role in (source, ~source):
        check_actor(outward, run(receive_external=~source, emit=~role), role)
    traces = {
        "intact": normal,
        "opposite": swap,
        "outward": outward,
        "one_way_swap": one_way_swap,
        "mute_exposed": run(emit=~source),
        "mute_neighbor": run(emit=source),
        "silent": run(receive_external=torch.zeros_like(source)),
    }
    for t in range(cfg.steps):
        mask = torch.zeros_like(transmit).contiguous()
        mask[t] = source
        traces[f"exchange_{t}"] = replay(normal, mask)
    # Each query occupies two bits, in the same order as the earlier survey.
    codes = sum(
        outcomes(traces[k], plan, n, pairs) << (2 * i) for i, k in enumerate(names(cfg))
    )
    return {
        "choices": codes,
        "emissions": messages(normal, plan, n, pairs),
        "outward_emissions": messages(outward, plan, n, pairs),
    }


def probe(model, cfg, genomes, chunk=2):
    if chunk < 1:
        raise ValueError("Expected a positive chunk size")
    course = ClearingCourse(cfg, "cpu")
    blocks = [
        block(model, course, {k: v[i : i + chunk] for k, v in genomes.items()})
        for i in range(0, len(genomes["afferent"]), chunk)
    ]
    return {k: torch.cat([b[k] for b in blocks]) for k in blocks[0]}


def measure(records, cfg, params):
    shape = (params.worlds, len(BITS), params.population // 2)
    queries = names(cfg)
    x = records["choices"]
    if (
        x.shape != shape
        or x.is_floating_point()
        or x.min() < 0
        or x.max() >= 4 ** len(queries)
    ):
        raise ValueError("Invalid packed choice history")
    scores = {k: (x >> (2 * i)) & 3 for i, k in enumerate(queries)}
    paired = len(BITS) // 2
    for k in ("mute_exposed", "silent"):
        v = scores[k] // 2
        if not (v + v.roll(paired, 1) == 1).all():
            raise ValueError("Information reached an isolated receiver")
    for control, swap in (("intact", "opposite"), ("outward", "one_way_swap")):
        if not (scores[control] // 2 + (scores[swap] // 2).roll(paired, 1) == 1).all():
            raise ValueError("Receiver did not follow its twin inputs")
    if (
        not torch.equal(scores["outward"] % 2, scores["one_way_swap"] % 2)
        or not torch.equal(scores["exchange_0"], scores["intact"])
        or not torch.equal(scores[f"exchange_{cfg.decision}"], scores["intact"])
        or not torch.equal(
            scores[f"exchange_{cfg.decision - 1}"] % 2, scores["intact"] % 2
        )
        or not torch.equal(scores["mute_neighbor"] % 2, scores["silent"] % 2)
    ):
        raise ValueError("Information crossed a cut or impossible delay")

    def reduce(v):
        return v.double().mean((1, 2))

    metrics = {
        k: torch.stack([reduce(v % 2), reduce(v // 2)], -1) for k, v in scores.items()
    }
    releases = {}
    for tag in ("emissions", "outward_emissions"):
        codes = records[tag]
        if (
            codes.shape != (*shape, 2)
            or codes.is_floating_point()
            or codes.min() < 0
            or codes.max() >= 3**cfg.steps
        ):
            raise ValueError("Invalid emission history")
        sequence = (codes.unsqueeze(-1) // (3 ** torch.arange(cfg.steps))) % 3
        changed = sequence != sequence.roll(paired, 1)
        if changed[..., 0, 0].any() or changed[..., 1, :2].any():
            raise ValueError("A signal changed before the body could receive it")
        if tag == "emissions":
            same = (~changed[..., 1, : cfg.decision]).all(-1)
            shifted = scores["intact"] % 2 != scores["opposite"] % 2
            if (same & shifted).any():
                raise ValueError("Response changed with identical incoming trace")
            metrics["changed_releases"] = reduce(changed)
            metrics["any_change"] = reduce(changed[..., : cfg.decision].any(-1))
            metrics["changed_intake"] = reduce(shifted)
        releases[tag] = reduce(sequence.ne(0).sum(-1))
    metrics.update(releases)
    metrics["effect"] = metrics["intact"][:, 0] - metrics["opposite"][:, 0]
    metrics["advantage"] = (
        2
        * (
            metrics["intact"]
            - torch.stack(
                [metrics["mute_exposed"][:, 0], metrics["mute_neighbor"][:, 1]], -1
            )
        )
        - cfg.cost * releases["emissions"]
    )
    metrics["outward_advantage"] = -cfg.cost * releases["outward_emissions"]
    return {k: v.tolist() for k, v in metrics.items()}


def aggregate(rows):
    output = {}
    for path in dict.fromkeys(r["path"] for r in rows):
        by_group = {}
        for group in channels.GROUPS:
            blocks = sorted(
                [r for r in rows if r["group"] == group and r["path"] == path],
                key=lambda v: v["seed"],
            )
            if not blocks:
                raise ValueError("Missing parent condition")
            values = {
                k: torch.tensor(
                    [r["metrics"][k] for r in blocks], dtype=torch.float64
                ).flatten(0, 1)
                for k in blocks[0]["metrics"]
            }
            means = {k: v.mean(0).tolist() for k, v in values.items()}
            impact = values["advantage"].mean(1)
            by_group[group] = {
                "means": means,
                "effect": paired_estimate(values["effect"], seed=BOOT_SEED),
                "energy": paired_estimate(impact, seed=BOOT_SEED),
            }
        output[path] = by_group
    if "return" in output:
        contrasts = []
        for group in channels.GROUPS:
            d = torch.tensor(
                output["return"][group]["effect"]["differences"], dtype=torch.float64
            ) - torch.tensor(
                output["outward"][group]["effect"]["differences"], dtype=torch.float64
            )
            output["return"][group]["comparison"] = paired_estimate(d, seed=BOOT_SEED)
            contrasts.append(d)
        output["primary"] = paired_estimate(
            torch.stack(contrasts).mean(0), seed=BOOT_SEED
        )
    return output


def settings(experiment):
    if experiment == "original":
        return ("other",), channels.SEEDS
    if experiment == "fresh":
        return return_path.PATHS, return_path.SEEDS
    raise ValueError("Unknown cohort")


def study(root, out, experiment, *, seeds=None, chunk=2, resume=False):
    paths, normal = settings(experiment)
    if seeds is None:
        seeds = normal
    rows = []
    design = None
    for seed in seeds:
        for group in channels.GROUPS:
            for path in paths:
                key = f"{group}-{path}-{seed}.json.gz"
                genes, info = origin.read(root / key)
                if path == "other":
                    channels.check(info, group, path, seed)
                else:
                    return_path.validate(info, group, path, seed)
                if design is not None and info["design"] != design:
                    raise ValueError("Mismatched selection specification")
                design = info["design"]
                params = origin.Design(**design)
                cfg, model, _ = params.setup(group)
                if resume and (out / key).exists():
                    data = {k: torch.tensor(v) for k, v in load(out / key).items()}
                else:
                    data = probe(model, cfg, genes, chunk)
                metrics = measure(data, cfg, params)
                save(out / key, {k: v.tolist() for k, v in data.items()})
                rows.append(
                    {"seed": seed, "group": group, "path": path, "metrics": metrics}
                )
                print(
                    key,
                    "effect",
                    sum(metrics["effect"]) / params.worlds,
                    "energy",
                    float(torch.tensor(metrics["advantage"]).mean()),
                    flush=True,
                )
    save(
        out / "summary.json",
        {
            "experiment": experiment,
            "seeds": seeds,
            "design": design,
            "queries": names(cfg),
            "roles": ["exposed", "neighbor"],
            "torch": str(torch.__version__),
            "device": "cpu",
            "blocks": rows,
            "summary": aggregate(rows),
        },
    )


def audit(out):
    meta = load(out / "summary.json")
    design = origin.Design(**meta["design"])
    cfg, _, _ = design.setup("mixed")
    paths, _ = settings(meta["experiment"])
    if (
        meta["queries"] != list(names(cfg))
        or meta["roles"] != ["exposed", "neighbor"]
        or len(set(meta["seeds"])) != len(meta["seeds"])
    ):
        raise ValueError("Mismatched directed intervention names")
    rows = []
    for seed in meta["seeds"]:
        for group in channels.GROUPS:
            for path in paths:
                key = f"{group}-{path}-{seed}.json.gz"
                data = {k: torch.tensor(v) for k, v in load(out / key).items()}
                rows.append(
                    {
                        "seed": seed,
                        "group": group,
                        "path": path,
                        "metrics": measure(data, cfg, design),
                    }
                )
    if meta["blocks"] != rows or meta["summary"] != aggregate(rows):
        raise ValueError("Inconsistent outcomes or estimates")
    return len(rows) * design.worlds


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--experiment", choices=("original", "fresh"), default="original")
    p.add_argument("--root", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--seeds", nargs="+", type=int)
    p.add_argument("--chunk", type=int, default=2)
    p.add_argument("--audit", action="store_true")
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(2)
    out = args.out or Path("runs/return-eval") / args.experiment
    if not args.audit:
        root = (
            args.root
            or Path("results")
            / ("channels" if args.experiment == "original" else "return-path")
            / "policies"
        )
        study(
            root,
            out,
            args.experiment,
            seeds=args.seeds,
            chunk=args.chunk,
            resume=args.resume,
        )
    print("Verified", audit(out), "populations.")
