"""Exchange active brains and physical deposits at one time, then resume feedback."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from alife.analysis.estimates import paired_estimate
from alife.experiments import channels, origin
from alife.experiments.archive import load, save
from alife.experiments.evaluate_origin import BITS, expose, factorial, outcomes
from alife.experiments.field_memory import twist
from alife.habitats.signaling import act
from alife.learning.signaling import ClearingCourse
from alife.spatial.transport import concentrations

# Low bit = earlier deposits, next = last release, high = neural activations.
INTERVENTIONS = (
    "intact",
    "older",
    "recent",
    "field",
    "activity",
    "activity_older",
    "activity_recent",
    "all",
)
CONTROLS = ("one_step", "rescaled", "suppressed")
TIMES = (2, 3, 4, 5, 6)
BOOTSTRAP = 107051


def resume(model, course, genes, plan, trace, *, tick, mask=0, control=None):
    """Resume from the state after tick-1. Only emissions before tick can move.

    Scent is computed anew at every step from the altered history and fresh
    actions. Other observations are exogenous until the single terminal intake.
    The body cannot sense its balance. The initial contact is already over.
    """
    if (control is None and (tick not in TIMES or mask not in range(8))) or (
        control is not None and (control not in CONTROLS or tick != 1 or mask)
    ):
        raise ValueError("Incompatible exchange or intervention")
    cfg = course.cfg
    memory = trace.signals["activity"][tick - 1]
    if mask & 4:
        memory = twist(memory)
    old = trace.events["release"][: tick - 1]
    last = trace.events["release"][tick - 1]
    if mask & 1:
        old = old.roll(len(last) // 2, 1)
    if mask & 2:
        last = twist(last)
    history = [*old.unbind(0), last]
    state = {"activity": memory}
    for t in range(tick, cfg.steps):
        if control == "suppressed":
            concentration = torch.zeros_like(last)
        else:
            concentration = concentrations(
                course.internal,
                torch.stack(history),
                horizon=1 if control else None,
                preserve_constant=control == "rescaled",
            )
        obs = {k: v[t] for k, v in trace.measurements.items()}
        obs["scent"] = (cfg.gain * concentration).asinh()
        decision = model(obs, state, genes, None)
        state = decision.memory
        history.append(act(obs, decision.actions, {})["trace"])
    selected = (
        obs["sites"].gather(-1, decision.actions["port"].unsqueeze(-1)).squeeze(-1)
    )
    return ((selected == plan.effect) & plan.first.ne(0)).any(1)


@torch.inference_mode()
def block(model, course, genomes):
    n, slots = genomes["afferent"].shape[:2]
    pairs = slots // 2
    plan = factorial(n * pairs)
    genes = expose(genomes)
    trial = course.run(
        model, plan, None, inherited=genes, isolated=True, diagnostics=True
    )
    if course.cfg.decision != TIMES[-1]:
        raise ValueError("The assay requires a fixed delay")
    for k, reading in trial.measurements.items():
        if k != "scent":
            torch.testing.assert_close(
                reading[2:], reading[2:].roll(len(plan.first) // 2, 1), rtol=0, atol=0
            )

    def run(**kw):
        success = resume(model, course, genes, plan, trial, **kw)
        return success.view(len(BITS), n, pairs).transpose(0, 1)

    codes = []
    baseline = outcomes(trial, plan, n, pairs) % 2
    for tick in TIMES:
        choices = [run(tick=tick, mask=m) for m in range(8)]
        if not torch.equal(choices[0], baseline):
            raise RuntimeError("Resuming the intact branch changed intake")
        codes.append(sum(x.int() * (2**m) for m, x in enumerate(choices)))
    codes.append(
        sum(run(tick=1, control=c).int() * (2**i) for i, c in enumerate(CONTROLS))
    )
    return torch.stack(codes, 1)


def unpack(codes):
    if (
        codes.ndim != 4
        or codes.shape[1:3] != (len(TIMES) + 1, len(BITS))
        or codes.is_floating_point()
        or codes.min() < 0
        or codes.max() > 255
        or codes[:, -1].max() >= 8
    ):
        raise ValueError("Bad packed observations")
    experiments = codes[:, :-1]
    tests = {k: (experiments & (1 << i)).bool() for i, k in enumerate(INTERVENTIONS)}
    for i in range(4):
        if not torch.equal(
            tests[INTERVENTIONS[i]],
            ~tests[INTERVENTIONS[7 - i]].roll(len(BITS) // 2, 2),
        ):
            raise ValueError("Paired intervention failed to reproduce opposite intake")
    base = tests["intact"]
    if not (base == base[:, :1]).all() or not torch.equal(
        tests["older"][:, 0], base[:, 0]
    ):
        raise ValueError("Different intact lives or pre-feedback leakage")
    controls = {k: (codes[:, -1] & (1 << i)).bool() for i, k in enumerate(CONTROLS)}
    return tests, controls


def measure(codes):
    tests, controls = unpack(codes)
    scores = {k: v.double().mean((2, 3)) for k, v in tests.items()}
    primary = (scores["intact"] - scores["older"])[:, 1:].mean(1)
    return {
        "exchanges": {k: v.tolist() for k, v in scores.items()},
        "controls": {k: v.double().mean((1, 2)).tolist() for k, v in controls.items()},
        "primary": primary.tolist(),
    }


def probe(model, cfg, genomes, *, chunk=2):
    if chunk <= 0:
        raise ValueError("Use a positive chunk size")
    course = ClearingCourse(cfg, "cpu")
    return torch.cat(
        [
            block(model, course, {k: v[i : i + chunk] for k, v in genomes.items()})
            for i in range(0, len(genomes["afferent"]), chunk)
        ]
    )


def aggregate(rows):
    if not rows:
        raise ValueError("Empty study")
    results = {}
    values = {}
    for arm in dict.fromkeys(r["arm"] for r in rows):
        sub = sorted((r for r in rows if r["arm"] == arm), key=lambda r: r["seed"])
        group = {}
        for family in ("exchanges", "controls"):
            group[family] = {
                key: torch.tensor([r[family][key] for r in sub], dtype=torch.float64)
                .flatten(0, 1)
                .mean(0)
                .tolist()
                for key in sub[0][family]
            }
        d = torch.tensor([r["primary"] for r in sub], dtype=torch.float64).flatten()
        values[arm] = d
        results[arm] = {**group, "estimate": paired_estimate(d, seed=BOOTSTRAP)}
    if "mixed" in results or "siblings" in results:
        left, right = (
            [r["seed"] for r in rows if r["arm"] == a] for a in channels.GROUPS
        )
        if not left or sorted(left) != sorted(right):
            raise ValueError("Mismatched tests of isolation pathways")
        results["matched"] = paired_estimate(
            (values["mixed"] + values["siblings"]) * 0.5, seed=BOOTSTRAP
        )
    return results


def previous(codes, first):
    tests, controls = unpack(codes)
    pairs = {
        "intact": "intact",
        "activity": "switch_private",
        "field": "switch_scent",
        "all": "switch_both",
    }
    for name, other in pairs.items():
        if not torch.equal(tests[name][:, -1], first[other]):
            raise ValueError("Does not match the final decision intervention")
    if not torch.equal(controls["suppressed"], first["silent_sequence"]):
        raise ValueError("Inconsistent suppression control")


def study(root, out, experiment, *, seeds=None, reference=None, chunk=2):
    if experiment == "original":
        groups = ("isolation",)
        defaults = origin.SEEDS
    else:
        groups = channels.GROUPS
        defaults = channels.SEEDS
    seeds = defaults if seeds is None else seeds
    rows = []
    design = None
    for seed in seeds:
        for arm in groups:
            label = "isolation" if experiment == "original" else f"{arm}-own"
            genes, meta = origin.read(root / f"{label}-{seed}.json.gz")
            if experiment == "original":
                # The first cohort predates the independent pathway switches.
                # Its isolation arm fixes self access on and cross access off.
                if (
                    meta["arm"],
                    meta["seed"],
                    meta.get("sense_own", True),
                    meta.get("transmission", False),
                ) != ("isolation", seed, True, False):
                    raise ValueError("Expected an isolated origin population")
            else:
                channels.check(meta, arm, "own", seed)
            if design is not None and meta["design"] != design:
                raise ValueError("Inconsistent population design")
            design = meta["design"]
            cfg, model, _ = origin.Design(**design).setup("isolation")
            codes = probe(model, cfg, genes, chunk=chunk)
            if reference is not None:
                from alife.experiments.field_memory import unpack as unpack_reference

                if experiment != "original":
                    raise ValueError("Only original lines have prior interventions")
                previous(
                    codes,
                    unpack_reference(torch.tensor(load(reference / f"{seed}.json.gz"))),
                )
            record = {"arm": arm, "seed": seed, **measure(codes)}
            print(
                arm,
                seed,
                "old field effect",
                sum(record["primary"]) / len(codes),
                flush=True,
            )
            rows.append(record)
            save(out / f"{arm}-{seed}.json.gz", codes.tolist())
    save(
        out / "summary.json",
        {
            "experiment": experiment,
            "design": design,
            "seeds": seeds,
            "torch": str(torch.__version__),
            "device": "cpu",
            "times": TIMES,
            "interventions": INTERVENTIONS,
            "controls": CONTROLS,
            "blocks": rows,
            "summary": aggregate(rows),
        },
    )


def audit(out):
    data = load(out / "summary.json")
    if (
        data["times"] != list(TIMES)
        or data["interventions"] != list(INTERVENTIONS)
        or data["controls"] != list(CONTROLS)
        or data["experiment"] not in ("original", "fresh")
        or len(set(data["seeds"])) != len(data["seeds"])
    ):
        raise ValueError("Incompatible treatment schedule")
    design = origin.Design(**data["design"])
    arms = ("isolation",) if data["experiment"] == "original" else channels.GROUPS
    blocks = []
    for seed in data["seeds"]:
        for arm in arms:
            codes = torch.tensor(load(out / f"{arm}-{seed}.json.gz"))
            if codes.shape != (
                design.worlds,
                len(TIMES) + 1,
                len(BITS),
                design.population // 2,
            ):
                raise ValueError("Population dimensions disagree")
            blocks.append({"arm": arm, "seed": seed, **measure(codes)})
    if blocks != data["blocks"] or aggregate(blocks) != data["summary"]:
        raise ValueError("Inconsistent endpoint measurement")
    return len(blocks) * design.worlds


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--experiment", choices=("original", "fresh"), default="original")
    p.add_argument("--root", type=Path)
    p.add_argument("--reference", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--chunk", type=int, default=2)
    p.add_argument("--seeds", nargs="+", type=int)
    p.add_argument("--audit", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(2)
    out = args.out or Path("runs/persistence") / args.experiment
    if not args.audit:
        root = (
            args.root
            or Path("results")
            / ("origin" if args.experiment == "original" else "channels")
            / "policies"
        )
        study(
            root,
            out,
            args.experiment,
            seeds=args.seeds,
            reference=args.reference,
            chunk=args.chunk,
        )
    print("Verified", audit(out), "populations.")
