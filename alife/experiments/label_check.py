"""Reassign arbitrary colors, reverse the unused labels, or repeat in fresh worlds."""

from __future__ import annotations

from itertools import combinations
from pathlib import Path

import torch

from alife.analysis import disposition as populations
from alife.analysis import newborn as assay
from alife.analysis.measurements import decode
from alife.experiments import disposition as d
from alife.experiments import evaluate_disposition as e
from alife.experiments.archive import load, save

ARCHIVE = Path("results/disposition")
OUT = Path("runs/disposition-check")
OFFSET = 300000
SHUFFLE = 257211


class ReversedLabels(d.h.Nursery):
    def catalog(self, layout, rng):
        if self.cfg.predictable:
            raise ValueError("Only reverse unused assignments")
        data = super().catalog(layout, rng)
        return {**data, "effects": ~data["effects"]}


def differences(record, history):
    """Recount first-approach outcomes directly from the commands."""
    settings = record["settings"]
    alive, _ = history.donors()
    shape = torch.Size(
        (
            len(settings["links"]),
            len(settings["past"]),
            len(settings["needs"]),
            assay.STEPS,
            *alive.shape,
            settings["repeats"],
            4,
        )
    )
    code = decode(record["choices"], shape)
    rows = code[
        :,
        settings["past"].index("new"),
        [x[0] for x in settings["needs"]].index("frail"),
    ]
    if not torch.equal(
        (rows[:, 0] > 0), alive[None, :, :, None, None].expand_as(rows[:, 0])
    ):
        raise ValueError("Invalid donor mask")
    # Average repeats separately for each of the four materials. Every
    # founding world has equal weight even if it left no descendants.
    contacts = (rows > 10).double().sum((1, 3, 4))
    per_world = contacts / (alive.sum(1).clamp_min(1)[:, None] * settings["repeats"])
    active, silent = [settings["links"].index(k) for k in ("connections", "marker")]
    return per_world[active] - per_world[silent]


def randomization(values, labels, *, seed=SHUFFLE, repeats=65536):
    """Two-sided conditional reference under independent two-of-four assignments."""
    if (
        values.shape != labels.shape
        or values.ndim != 3
        or values.shape[-1] != 4
        or labels.dtype != torch.bool
        or (labels.sum(-1) != 2).any()
        or not values.isfinite().all()
        or not values.numel()
        or repeats < 1
    ):
        raise ValueError(
            "Use every world, four finite differences and two positive labels"
        )
    values = values.double()
    stats = (values * (labels.double() - 0.5)).sum(-1).mean(1)
    target = stats.mean().abs()
    contrasts = torch.full((6, 4), -0.5, dtype=values.dtype)
    for j, pair in enumerate(combinations(range(4), 2)):
        contrasts[j, list(pair)] = 0.5
    alternatives = values.flatten(0, 1) @ contrasts.T
    g = torch.Generator().manual_seed(seed)
    n = len(alternatives)
    results = []
    for i in range(0, repeats, 1024):
        groups = torch.randint(6, (min(1024, repeats - i), n), generator=g)
        results.append(alternatives[torch.arange(n), groups].mean(1))
    reference = torch.cat(results)
    exceed = int((reference.abs() >= target - 1e-13).sum())
    return {
        "seed": seed,
        "repeats": repeats,
        "fits": stats.tolist(),
        "observed": float(stats.mean()),
        "at_least_as_extreme": exceed,
        "two_sided": (exceed + 1) / (repeats + 1),
        "central_95": torch.quantile(
            reference, torch.tensor([0.025, 0.975], dtype=torch.double)
        ).tolist(),
    }


def shuffle(original=ARCHIVE):
    estimates = load(original / "evaluation" / "summary.json")
    values, labels = [], []
    for i, policy in enumerate(d.SEEDS):
        source = f"random-{policy}.json.gz"
        raw = load(original / "populations" / source)["data"]
        history = populations.inspect(raw, d.condition("random"), d.DESIGN)
        per_material = differences(load(original / "evaluation" / source), history)
        observed = ((history.labels.double() - 0.5) * per_material).sum(-1).mean()
        expected = estimates["fits"]["random." + e.MAIN][i][0]
        if abs(float(observed) - expected) > 1e-12 or estimates["seeds"][i] != policy:
            raise ValueError("Independent recount changed the archived comparison")
        if i:
            values.append(per_material)
            labels.append(history.labels)
    return randomization(torch.stack(values), torch.stack(labels))


@torch.inference_mode()
def reverse(
    policy,
    original=ARCHIVE,
    *,
    root=d.n.r.ROOT,
    policies=d.n.POLICIES,
    design=d.DESIGN,
    device="cpu",
    capture=0,
):
    """Only the catalog labels should change, including at the final assay."""
    cfg = d.settings(policy, "random", design, policies, root)
    census = d.condition("random", design)
    model = d.n.r.read(policies, "buffered", policy, root=root).to(device)
    sim = d.population(model, census)
    sim.habitat = ReversedLabels(census.scene, census.law, census.founders).to(device)
    raw, history = populations.follow(sim, cfg["seed"], design, census, capture=capture)
    filename = f"random-{policy}.json.gz"
    old, previous = d.read(original / "populations" / filename, cfg, design)
    old["catalog"]["labels"] = (~previous.labels).tolist()
    if old != raw:
        raise ValueError("Changing arbitrary labels changed the population history")
    scene = assay.probe.arena(d.n.r.SCENE)
    saved = load(original / "evaluation" / filename)
    choices = assay.sample(
        model,
        history,
        scene,
        d.h.LAW,
        policy + 70500,
        repeats=saved["settings"]["repeats"],
        batch_size=saved["settings"]["batch_size"],
    )
    if choices != saved["choices"]:
        raise ValueError("Changing arbitrary labels changed first contact")
    print(policy, "identical population and choices", flush=True)


def main():
    cli = d.n.parser(__doc__)
    cli.set_defaults(out=OUT)
    cli.add_argument("operation", choices=("shuffle", "reverse", "fresh", "assay"))
    cli.add_argument("--original", type=Path, default=ARCHIVE)
    cli.add_argument("--seeds", type=int, nargs="+", choices=d.SEEDS, default=d.SEEDS)
    opts = vars(cli.parse_args())
    operation, out, original = (opts.pop(k) for k in ("operation", "out", "original"))
    if out.resolve() == original.resolve():
        cli.error("Use a separate output directory for replication")
    if operation == "shuffle":
        result = shuffle(original)
        path = out / "shuffle.json"
        if opts["audit"] or opts["reproduce"]:
            if result != load(path):
                raise ValueError("Changed randomization check")
        else:
            save(path, result)
        print(result)
    elif operation == "reverse":
        if opts["audit"] or opts["reproduce"] or opts["resume"]:
            cli.error("Reversal always checks the original archives")
        for policy in opts["seeds"]:
            reverse(
                policy,
                original,
                **{k: opts[k] for k in ("device", "capture", "root", "policies")},
            )
    elif operation == "fresh":
        d.study(out=out / "populations", seed_offset=OFFSET, **opts)
    else:
        if opts.pop("capture"):
            cli.error("Use capture for populations only")
        e.study(
            out=out / "evaluation",
            populations=out / "populations",
            seed_offset=OFFSET,
            **opts,
        )


if __name__ == "__main__":
    torch.set_num_threads(2)
    main()
