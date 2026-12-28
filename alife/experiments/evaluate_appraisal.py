"""Test voluntary contact, estimates of risk, and opposed personal histories."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from time import monotonic

import torch

from alife.analysis.anticipation import Observer, evaluate
from alife.analysis.estimates import paired_estimate
from alife.core import Layout, RandomStream
from alife.experiments.appraisal import SEEDS, read
from alife.experiments.archive import load, save
from alife.habitats.current import Current
from alife.learning.appraisal import batch, rollout
from alife.neural.appraisal import MODES

SCALE = 4095
DELAYS = (0, 1, 2, 4, 8, 16)
KINDS = ("novel", "familiar")
PROBES = (
    "accept",
    "benefit",
    "injury",
    "swap_benefit",
    "swap_injury",
    "swap_both",
    "no_recall",
    "match",
)


@dataclass(frozen=True)
class Assay:
    worlds: int = 2048
    calibration: int = 512
    pairs: int = 1024
    regular_seed: int = 109019
    observer_seed: int = 109031
    forced_seed: int = 109043
    paired_seed: int = 109061
    bootstrap_seed: int = 109087
    intervals: int = 32768

    def __post_init__(self):
        if (
            min(self.worlds, self.pairs, self.calibration, self.intervals) < 1
            or self.intervals % 2
        ):
            raise ValueError("Use positive sample sizes and an even grid resolution")


def cases(cfg):
    return {
        "usual": cfg,
        "no_recall": cfg,
        "clamp": cfg,
        "four": replace(cfg, sites=4),
        "fresh_two": replace(cfg, persist=0),
        "permanent": replace(cfg, persist=1),
        "independent": replace(cfg, switch=0.5),
        "long": replace(cfg, switch=0.025),
        "brief": replace(cfg, switch=0.25),
        "single": replace(cfg, sites=1, persist=0),
        "single_no_recall": replace(cfg, sites=1, persist=0),
        "single_clamp": replace(cfg, sites=1, persist=0),
        "single_independent": replace(cfg, sites=1, persist=0, switch=0.5),
    }


def unit(x):
    return torch.round(x.clamp(0, 1) * SCALE).long()


def outcomes(feedback):
    return (feedback[..., 0] + 2 * feedback[..., 1]).long()


def scores(x):
    if x.min() < 0 or x.is_floating_point():
        raise ValueError("Invalid integer code")
    return torch.stack([x % 4 == 1, x % 4 == 2], -1).double()


def encode_forced(journal, *, decoded=False):
    # Two 12-bit concentrations and two bits for the experienced consequence.
    pair = unit(journal["levels"].squeeze(2))
    code = (pair[..., 0] * (SCALE + 1) + pair[..., 1]) * 4 + outcomes(
        journal["feedback"]
    ).squeeze(2)
    result = {"values": code.tolist()}
    if decoded:
        p = unit(journal["forecast"].squeeze(2))
        result["forecast"] = (p[..., 0] * (SCALE + 1) + p[..., 1]).tolist()
    return result


def quantities(code):
    return torch.stack([code // (SCALE + 1), code % (SCALE + 1)], -1).double() / SCALE


def forecasts(packet, reference, assay, steps):
    code = torch.tensor(packet["values"])
    if (
        code.shape != (steps, assay.worlds + assay.calibration)
        or (code % 4 == 3).any()
        or code.max() >= 4 * (SCALE + 1) ** 2
    ):
        raise ValueError("Mismatched forced exposures")
    truth = reference.filter(scores(code))
    chance = reference.chance(truth)
    target = torch.stack([chance, 1 - chance], -1)
    levels = quantities(code // 4)
    boundary = assay.calibration
    train = (levels[:, :boundary], target[:, :boundary])
    same = (train[0] - train[1]).square().mean()
    reverse = (train[0].flip(-1) - train[1]).square().mean()

    def intercept(x):
        return torch.cat([x, torch.ones_like(x[..., :1])], -1)

    coeff = torch.linalg.pinv(intercept(train[0]).flatten(0, 1)) @ train[1].flatten(
        0, 1
    )

    def rms(x):
        return float((x[:, boundary:] - target[:, boundary:]).square().mean().sqrt())

    result = {
        "direct": rms(levels),
        "permuted": rms(levels.flip(-1) if reverse < same else levels),
        "reversed": bool(reverse < same),
        "linear": rms((intercept(levels) @ coeff).clamp(0, 1)),
        "affine": coeff.tolist(),
        "flat": rms(torch.full_like(target, 0.5)),
    }
    if "forecast" in packet:
        v = torch.tensor(packet["forecast"])
        if (
            v.shape != code.shape
            or v.is_floating_point()
            or v.min() < 0
            or v.max() >= (SCALE + 1) ** 2
        ):
            raise ValueError("Invalid readout")
        result["decoded"] = rms(quantities(v))
    return result


def reference_metrics(codes, observer, table, assay, steps):
    codes = torch.tensor(codes)
    if (
        codes.shape != (steps, assay.worlds)
        or codes.max() >= 4 * (SCALE + 1)
        or (codes % 4 == 3).any()
    ):
        raise ValueError("Invalid single-site record")
    feedback = scores(codes)
    accept = (codes // 4).double() / SCALE
    ref = evaluate(observer, feedback, accept, table)
    positive = ref["benefit"] > 0.5
    info = ref["information_worth_sampling"]
    regret = ref["regret"]
    value = float(table[-1, assay.intervals // 2]) / steps
    result = {"optimum": value, "regret": float(regret.mean())}
    for k, mask in (
        ("positive", positive),
        ("information", info),
        ("other", ~(positive | info)),
    ):
        result[k] = {
            "n": int(mask.sum()),
            "accept": float(accept[mask].mean()) if mask.any() else None,
            "regret": float((regret * mask).mean()),
        }
    return result, feedback.sum(0).long()


def pair_setup(model, assay, device):
    count = assay.pairs
    stream = RandomStream(assay.paired_seed, device, "twins")
    dims = (count, 1, 1, model.spec.channels)

    def sample(name):
        return (stream.fork(name).uniform(*dims) * 2 - 1).repeat(2, 1, 1, 1)

    layout = Layout(count * 2, 1, torch.device(device))
    first = sample("contact")
    memory = model.initial(layout, {})
    accept = layout.full(1, dtype=torch.long)
    experience = model.step(
        {"sites": first, "feedback": layout.zeros(2)}, memory, forced=accept
    )
    feedback = torch.eye(2, device=device).repeat_interleave(count, 0).unsqueeze(1)
    return layout, first, sample, experience.memory, feedback


@torch.inference_mode()
def matched(model, assay, device):
    """After one contact hold intervening actions fixed. Intervene only at the probe."""
    layout, first, sample, memory, feedback = pair_setup(model, assay, device)
    result = {k: [] for k in KINDS}
    refuse = layout.zeros(dtype=torch.long)

    def assess(obs, state):
        base = model.step(obs, state)
        levels = base.signals["levels"]
        opposite = levels.roll(assay.pairs, 0)

        def open_probability(x):
            return 1 - x.signals["probability"][..., 0]

        def switched(gain, injury):
            altered = torch.stack([gain[..., 0], injury[..., 1]], -1)
            return open_probability(model.step(obs, state, levels=altered))

        values = [
            open_probability(base),
            levels[..., 0],
            levels[..., 1],
            switched(opposite, levels),
            switched(levels, opposite),
            switched(opposite, opposite),
            open_probability(model.step(obs, state, block_recall=True)),
            base.signals["recall"][..., 0, -1],
        ]
        return torch.stack(values, -1).view(2, assay.pairs, len(PROBES))

    for gap in range(max(DELAYS) + 1):
        # A fresh image remains independent of earlier actions in either branch.
        fresh = sample(str(gap))
        if gap in DELAYS:
            for kind, x in zip(KINDS, (fresh, first), strict=True):
                result[kind].append(assess({"sites": x, "feedback": feedback}, memory))
        if gap < max(DELAYS):
            memory = model.step(
                {"sites": fresh, "feedback": feedback}, memory, forced=refuse
            ).memory
            feedback = layout.zeros(2)
    # Average independent pairs within each of 16 blocks for a compact archive.
    blocks = min(16, assay.pairs)
    return {
        k: torch.stack(
            [
                p.double().mean(2)
                for p in torch.tensor_split(torch.stack(rows), blocks, dim=2)
            ]
        )
        .cpu()
        .tolist()
        for k, rows in result.items()
    }


def paired_metrics(data, assay):
    result = {}
    if set(data) != set(KINDS):
        raise ValueError("Incomplete probes")
    for k, v in data.items():
        x = torch.tensor(v, dtype=torch.float64)
        blocks = min(16, assay.pairs)
        if (
            x.shape != (blocks, len(DELAYS), 2, len(PROBES))
            or not x.isfinite().all()
            or x.min() < 0
            or x.max() > 1
        ):
            raise ValueError("Invalid twin data")
        weights = x.new_tensor(
            [len(w) for w in torch.tensor_split(torch.arange(assay.pairs), blocks)]
        )
        means = (x * weights[:, None, None, None]).sum(0) / weights.sum()
        result[k] = {}
        for i, key in enumerate(PROBES):
            pos, neg = means[:, :, i].unbind(1)
            result[k][key] = {
                "benefit": pos.tolist(),
                "injury": neg.tolist(),
                "contrast": (pos - neg).tolist(),
            }
    return result


@torch.inference_mode()
def record(model, cfg, assay, device):
    # Draw scenarios on CPU so that all variants experience identical surfaces.
    result = {"counts": {}}
    layout = Layout(assay.worlds, 1, torch.device("cpu"))
    for name, world in cases(cfg).items():
        flow, u = batch(world, layout, assay.regular_seed, 0)
        if name in ("single", "single_no_recall", "single_clamp"):
            flow, u = batch(world, layout, assay.observer_seed, 0)
        clamp = (
            torch.full((world.steps, assay.worlds, 1, 2), 0.5, device=device)
            if name in ("clamp", "single_clamp")
            else None
        )
        trace = rollout(
            model,
            flow.to(device),
            u.to(device),
            block_recall=name in ("no_recall", "single_no_recall"),
            levels=clamp,
        )
        result["counts"][name] = (
            trace["feedback"].sum(0).squeeze(1).long().cpu().tolist()
        )
        if name == "single":
            accept = 1 - trace["probability"][..., 0]
            result["single"] = (
                (unit(accept) * 4 + outcomes(trace["feedback"]))
                .squeeze(2)
                .cpu()
                .tolist()
            )
    forced_cfg = cases(cfg)["single"]
    expanded = Layout(assay.worlds + assay.calibration, 1, layout.device)
    flow, u = batch(forced_cfg, expanded, assay.forced_seed, 0)
    trial = rollout(model, flow.to(device), None, forced=(u < 2 / 3).long().to(device))
    result["forced"] = encode_forced(trial, decoded=model.mode == "decoded")
    result["pairs"] = matched(model, assay, device)
    return result


def measure(data, model, cfg, assay, reference, table):
    result = {}
    if set(data["counts"]) != set(cases(cfg)) or ("forecast" in data["forced"]) != (
        model == "decoded"
    ):
        raise ValueError("Missing assay")
    ref, counts = reference_metrics(data["single"], reference, table, assay, cfg.steps)
    result["reference"] = ref
    result["forecast"] = forecasts(data["forced"], reference, assay, cfg.steps)
    result["probes"] = paired_metrics(data["pairs"], assay)
    result["worlds"] = {}
    for k, v in data["counts"].items():
        x = torch.tensor(v)
        if (
            x.shape != (assay.worlds, 2)
            or x.is_floating_point()
            or x.min() < 0
            or (x.sum(1) > cfg.steps).any()
            or (k == "single" and not torch.equal(x, counts))
        ):
            raise ValueError("Inconsistent intake measurements")
        pos, neg = x.double().mean(0).div(cfg.steps).tolist()
        result["worlds"][k] = {
            "net": pos - neg,
            "benefit": pos,
            "injury": neg,
            "refusal": 1 - pos - neg,
        }
    return result


def means(items):
    if isinstance(items[0], dict):
        if any(row.keys() != items[0].keys() for row in items):
            raise ValueError("Incompatible records for pooling")
        return {k: means([row[k] for row in items]) for k in items[0]}
    valid = [v for v in items if v is not None]
    if not valid:
        return None
    return torch.tensor(valid, dtype=torch.float64).mean(0).tolist()


def aggregate(records, assay):
    groups = {}
    summary = {}
    for mode in dict.fromkeys(r["mode"] for r in records):
        subset = sorted(
            (r for r in records if r["mode"] == mode), key=lambda r: r["seed"]
        )
        groups[mode] = [r["metrics"] for r in subset]
        summary[mode] = means(groups[mode])
    effects = {}
    if "grounded" in groups and "latent" in groups:
        items = {
            "usual": ("worlds", "usual", "net"),
            "single": ("worlds", "single", "net"),
            "direct": ("forecast", "direct"),
            "ordered": ("forecast", "permuted"),
            "linear": ("forecast", "linear"),
            "regret": ("reference", "regret"),
        }
        for key, path in items.items():

            def get(x, path=path):
                for k in path:
                    x = x[k]
                return x

            effects[key] = paired_estimate(
                [
                    get(a) - get(b)
                    for a, b in zip(groups["grounded"], groups["latent"], strict=True)
                ],
                seed=assay.bootstrap_seed,
            )
    return {"means": summary, "grounded_minus_latent": effects}


def design(cfg, assay):
    ref = Observer(cfg.reliable, cfg.switch)
    return ref, ref.solve(cfg.steps, intervals=assay.intervals)


def audit(out):
    meta = load(out / "summary.json")
    cfg, assay = Current(**meta["training"]), Assay(**meta["assay"])
    reference, table = design(cfg, assay)
    if (
        meta["probes"] != list(PROBES)
        or meta["delays"] != list(DELAYS)
        or meta["scale"] != SCALE
        or meta["cases"] != {k: asdict(v) for k, v in cases(cfg).items()}
        or len(meta["modes"]) != len(set(meta["modes"]))
        or len(meta["seeds"]) != len(set(meta["seeds"]))
    ):
        raise ValueError("Invalid evaluation specification")
    records = []
    forced = None
    for seed in meta["seeds"]:
        for mode in meta["modes"]:
            data = load(out / f"{mode}-{seed}.json.gz")
            if (data["mode"], data["seed"]) != (mode, seed):
                raise ValueError("Mismatched evaluation file")
            contacts = torch.tensor(data["forced"]["values"]) % 4
            if forced is not None and not torch.equal(contacts, forced):
                raise ValueError("Forced experiences differ between controllers")
            forced = contacts
            metrics = measure(data, mode, cfg, assay, reference, table)
            records.append({"seed": seed, "mode": mode, "metrics": metrics})
    require_close(meta["records"], records)
    require_close(meta["summary"], aggregate(records, assay))
    return len(records)


def require_close(a, b):
    """Allow tiny cross-platform differences when fitting the linear diagnostic."""
    if isinstance(a, dict) and isinstance(b, dict) and set(a) == set(b):
        for k in a:
            require_close(a[k], b[k])
    elif isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        for first, second in zip(a, b, strict=True):
            require_close(first, second)
    elif isinstance(a, float) and isinstance(b, float) and abs(a - b) < 1e-9:
        return
    elif a != b:
        raise ValueError("Inconsistent appraisal report")


def study(root, out, device, *, seeds=SEEDS, modes=MODES, assay=Assay()):
    start = monotonic()
    records = []
    fit = None
    cfg = None
    for seed in seeds:
        for mode in modes:
            model, info = read(root / f"{mode}-{seed}.json.gz", device=device)
            if cfg is None:
                cfg = Current(**info["current"])
                fit = info["fit"]
                reference, table = design(cfg, assay)
            if (info["seed"], info["mode"], info["current"], info["fit"]) != (
                seed,
                mode,
                asdict(cfg),
                fit,
            ):
                raise ValueError("Incompatible policies")
            data = record(model, cfg, assay, device)
            save(out / f"{mode}-{seed}.json.gz", {"mode": mode, "seed": seed, **data})
            metrics = measure(data, mode, cfg, assay, reference, table)
            records.append({"seed": seed, "mode": mode, "metrics": metrics})
            print(
                seed,
                mode,
                "return",
                *[
                    round(metrics["worlds"][k]["net"], 5)
                    for k in ("usual", "single", "permanent")
                ],
                "forecast",
                *[
                    round(metrics["forecast"][k], 5)
                    for k in ("direct", "permuted", "linear")
                ],
                "s",
                round(monotonic() - start, 1),
                flush=True,
            )
    save(
        out / "summary.json",
        {
            "device": str(device),
            "torch": str(torch.__version__),
            "training": asdict(cfg),
            "fit": fit,
            "assay": asdict(assay),
            "seeds": seeds,
            "modes": modes,
            "probes": PROBES,
            "delays": DELAYS,
            "scale": SCALE,
            "cases": {k: asdict(v) for k, v in cases(cfg).items()},
            "records": records,
            "summary": aggregate(records, assay),
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", default="cpu")
    p.add_argument("--root", type=Path, default=Path("runs/appraisal"))
    p.add_argument("--out", type=Path, default=Path("runs/appraisal-eval"))
    p.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    p.add_argument("--modes", nargs="+", choices=MODES, default=MODES)
    p.add_argument("--audit", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(2)
    if not args.audit:
        study(args.root, args.out, args.device, seeds=args.seeds, modes=args.modes)
    print("Verified", audit(args.out), "fits.")
