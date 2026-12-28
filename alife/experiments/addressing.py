"""Interchange sensation-to-key maps while keeping the policy and perception fixed."""

from __future__ import annotations

import argparse
from copy import deepcopy
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from time import monotonic

import torch
from torch import nn
from torch.nn import functional as F

from alife.analysis.estimates import paired_estimate
from alife.core import Layout, RandomStream
from alife.experiments import appraisal, foraging
from alife.experiments.archive import load, save
from alife.habitats.current import Current
from alife.learning.appraisal import batch, rollout

HOSTS = ("fixed", "grounded", "latent")
KEYS = (*HOSTS, "centered", "raw", "blocked")
TESTS = ("fresh", "independent", "usual", "permanent")
IMAGES = ("fresh", "repeat", "noisy")
MEASURES = ("cosine", "merge", "strength", "after_gain", "after_injury")
PILOT = 108007
RESAMPLE = 112057


@dataclass(frozen=True)
class Design:
    pairs: int = 4096
    lives: int = 2048
    walkers: int = 256
    horizon: int = 96
    probe_seed: int = 112007
    fresh_seed: int = 112019
    pair_seed: int = 112039
    move_seed: int = 112043

    def __post_init__(self):
        if min(self.pairs, self.lives, self.walkers, self.horizon) < 1:
            raise ValueError("Use nonempty histories")

    def body(self):
        return foraging.Life(
            worlds=self.walkers, steps=self.horizon, seed=self.move_seed
        )


class Centered(nn.Module):
    """Remove the response to a zero reading only in the memory pathway."""

    def __init__(self, codec):
        super().__init__()
        self.encoder = nn.Sequential(deepcopy(codec[0]), nn.Tanh())

    def forward(self, x):
        return self.encoder(x) - self.encoder(x.new_zeros(x.shape[-1]))


class Padded(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.width = width

    def forward(self, x):
        if self.width < x.shape[-1]:
            raise ValueError("Cannot preserve the raw measurement width")
        return F.pad(x, (0, self.width - x.shape[-1]))


def transplant(host, key, models):
    brain = deepcopy(models[host])
    if key in HOSTS:
        donor = models[key]
        if donor.spec != brain.spec:
            raise ValueError("Mismatched sensory or memory dimensions")
        brain.address_encoder = nn.Sequential(deepcopy(donor.codec[0]), nn.Tanh())
    elif key == "centered":
        brain.address_encoder = Centered(brain.codec)
    elif key == "raw":
        brain.address_encoder = Padded(brain.spec.latent)
    elif key != "blocked":
        raise ValueError("Unknown memory intervention")
    return brain.eval()


def environments(cfg, design):
    fresh = replace(cfg, sites=1, persist=0.0)
    return {
        "fresh": (fresh, design.fresh_seed),
        "independent": (replace(fresh, switch=0.5), design.fresh_seed),
        "usual": (cfg, design.pair_seed),
        "permanent": (replace(cfg, persist=1.0), design.pair_seed),
    }


def stimuli(model, design, device):
    stream = RandomStream(design.probe_seed, device, "address")
    shape = (design.pairs, 1, 1, model.spec.channels)

    def material(name):
        return stream.fork(name).uniform(*shape) * 2 - 1

    def read(mark, name):
        return mark + Current.noise * stream.fork(name).normal(*shape)

    mark = material("first")
    first = read(mark, "reading")
    return first, {
        "fresh": read(material("new"), "unseen"),
        "repeat": first,
        "noisy": read(mark, "later"),
    }


def probe(model, design, device, *, blocked=False):
    """Change the first contact's effect without changing any of the readings."""
    first, images = stimuli(model, design, device)
    layout = Layout(2 * design.pairs, 1, torch.device(device))
    accepted = layout.full(1, dtype=torch.long)
    memory = model.initial(layout, {})
    choice = model.step(
        {"sites": first.repeat(2, 1, 1, 1), "feedback": layout.zeros(2)},
        memory,
        forced=accepted,
        block_recall=blocked,
    )
    feedback = (
        torch.eye(2, device=device).repeat_interleave(design.pairs, 0).unsqueeze(1)
    )
    encode = (
        model.codec.encode if model.address_encoder is None else model.address_encoder
    )
    before = F.normalize(encode(first), dim=-1, eps=1e-6)
    results = {}
    for name, image in images.items():
        after = F.normalize(encode(image), dim=-1, eps=1e-6)
        cosine = (before * after).sum(-1).reshape(-1)
        twin = model.step(
            {"sites": image.repeat(2, 1, 1, 1), "feedback": feedback},
            choice.memory,
            block_recall=blocked,
        )
        signal = twin.signals
        better, worse = signal["probability"][..., 1].reshape(2, -1)
        strength = signal["recall"][..., 0, -1].reshape(2, -1)
        torch.testing.assert_close(strength[0], strength[1], atol=0, rtol=0)
        combined = torch.stack(
            [cosine, cosine.ge(model.book.match), strength[0], better, worse], -1
        )
        blocks = min(32, design.pairs)
        results[name] = [
            b.double().mean(0).tolist() for b in torch.tensor_split(combined, blocks)
        ]
    return results


def pack(journal):
    """Store each step as refusal or a numbered opening with sign bit."""
    action = journal["choice"].squeeze(-1)
    contact = journal["feedback"].squeeze(-2)
    if (
        action.shape[0] != 32
        or action.min() < 0
        or action.max() > 2
        or not torch.equal(contact.sum(-1), action.ne(0).float())
    ):
        raise ValueError("Expected 32 binary contacts at one or two sites")
    code = 2 * action - contact[..., 0].long()
    place = 5 ** torch.arange(16, device=code.device)
    return (code.T.reshape(-1, 2, 16) * place).sum(-1).tolist()


def unpack(data, design, sites):
    code = torch.tensor(data)
    if (
        code.shape != (design.lives, 2)
        or code.dtype != torch.int64
        or code.min() < 0
        or code.max() >= 5**16
    ):
        raise ValueError("Invalid contact record")
    values = ((code[..., None] // (5 ** torch.arange(16))) % 5).flatten(1)
    if values.max() > 2 * sites:
        raise ValueError("Unreachable intake port")
    return values


def stream_metrics(data, design, sites):
    values = unpack(data, design, sites)
    opened = values.ne(0).double()
    gain = values.remainder(2).double()
    return {
        "net": float((2 * gain - opened).mean()),
        "intake": float(opened.mean()),
        "gain": float(gain.mean()),
        "harm": float((opened - gain).mean()),
    }


def probe_metrics(data, design):
    if set(data) != set(IMAGES):
        raise ValueError("Missing sensory probe")
    result = {}
    n = min(32, design.pairs)
    sizes = torch.tensor(
        [len(t) for t in torch.tensor_split(torch.arange(design.pairs), n)]
    )
    for name, rows in data.items():
        v = torch.tensor(rows, dtype=torch.float64)
        if (
            v.shape != (n, len(MEASURES))
            or not v.isfinite().all()
            or v[:, 0].abs().max() > 1.000002
            or v[:, 1:].min() < 0
            or v[:, 1:].max() > 1
        ):
            raise ValueError("Invalid paired readings")
        avg = (v * sizes[:, None]).sum(0) / design.pairs
        d = dict(zip(MEASURES, avg.tolist(), strict=True))
        d["preference"] = d["after_gain"] - d["after_injury"]
        result[name] = d
    return result


@torch.inference_mode()
def record(models, design, device="cpu"):
    """One packet is a complete matched set of hosts and memory encoders."""
    layout = Layout(design.lives, 1, torch.device(device))
    tapes = {
        name: batch(cfg, layout, seed, 0)
        for name, (cfg, seed) in environments(Current(), design).items()
    }
    results = {}
    for host in HOSTS:
        rows = {}
        for key in KEYS:
            model = transplant(host, key, models)
            blocked = key == "blocked"
            tests = {}
            for name, (flow, draw) in tapes.items():
                journal = rollout(model, flow, draw, block_recall=blocked)
                if host == key:
                    original = rollout(models[host], flow, draw)
                    torch.testing.assert_close(original, journal, rtol=0, atol=0)
                tests[name] = pack(journal)
            data = {
                "probe": probe(model, design, device, blocked=blocked),
                "stream": tests,
            }
            if key in HOSTS:
                data["walker"] = foraging.evaluate(
                    model, "walker", "usual", design.body(), device
                )
            rows[key] = data
        results[host] = rows
    return results


def evaluate_packet(raw, design):
    if set(raw) != set(HOSTS) or any(set(k) != set(KEYS) for k in raw.values()):
        raise ValueError("Incomplete key exchange")
    result = {}
    worlds = environments(Current(), design)
    for host, rows in raw.items():
        outcomes = {}
        for key, r in rows.items():
            if set(r["stream"]) != set(TESTS) or ("walker" in r) != (key in HOSTS):
                raise ValueError("Missing or unexpected contact test")
            probes = probe_metrics(r["probe"], design)
            if key == "blocked":
                for t in probes.values():
                    if t["strength"] or (host == "fixed" and t["preference"]):
                        raise ValueError(
                            "Unexpected private information under blocked recall"
                        )
            else:
                exact = probes["repeat"]
                if abs(exact["strength"] - 1 / 1.1) > 2e-5 or exact["merge"] != 1:
                    raise ValueError("An exact repeat failed to match")
            data = {
                "probe": probes,
                "stream": {
                    name: stream_metrics(ledger, design, worlds[name][0].sites)
                    for name, ledger in r["stream"].items()
                },
            }
            if key in HOSTS:
                data["walker"] = foraging.reduce(r["walker"], design.body())
            outcomes[key] = data
        result[host] = outcomes
    for key in HOSTS:
        for name in IMAGES:
            for metric in ("cosine", "merge", "strength"):
                values = {result[h][key]["probe"][name][metric] for h in HOSTS}
                if len(values) != 1:
                    raise ValueError("Same keys gave different one-contact geometry")
    return result


def differences(record):
    home, away = record["fixed"]["fixed"], record["fixed"]["grounded"]

    def contrast(task, field, name):
        return home[task][name][field] - away[task][name][field]

    fresh = contrast("stream", "net", "fresh")
    independent = contrast("stream", "net", "independent")
    return {
        "strength": contrast("probe", "strength", "fresh"),
        "merge": contrast("probe", "merge", "fresh"),
        "fresh_preference": contrast("probe", "preference", "fresh"),
        "repeat_preference": contrast("probe", "preference", "repeat"),
        "noisy_preference": contrast("probe", "preference", "noisy"),
        "fresh_return": fresh,
        "independent_return": independent,
        "interaction": fresh - independent,
        "usual_return": contrast("stream", "net", "usual"),
        "permanent_return": contrast("stream", "net", "permanent"),
        "walker_time": home["walker"]["time"] - away["walker"]["time"],
    }


def average(values):
    if isinstance(values[0], dict):
        return {k: average([d[k] for d in values]) for k in values[0]}
    return sum(values) / len(values)


def summarize(records):
    main = [r["values"] for r in records if r["seed"] != PILOT]
    if not main:
        return {}
    details = [differences(v) for v in main]
    return {
        "seeds": [r["seed"] for r in records if r["seed"] != PILOT],
        "means": average(main),
        "fixed_advantage": {
            k: paired_estimate([d[k] for d in details], seed=RESAMPLE)
            for k in details[0]
        },
    }


def load_policies(root, seed, device):
    models = {}
    for name in HOSTS:
        model, meta = appraisal.read(root / foraging.tag(name, seed), device)
        if (meta["seed"], meta["mode"], meta["current"], meta["fit"]) != (
            seed,
            name,
            asdict(Current()),
            asdict(appraisal.Fit()),
        ):
            raise ValueError("Metadata for memory transplant does not match")
        models[name] = model
    return models


def check(packet, design, seed):
    if packet["design"] != asdict(design) or packet["seed"] != seed:
        raise ValueError("Incompatible transplant record")
    return {"seed": seed, "values": evaluate_packet(packet["records"], design)}


def study(root, out, device, *, seeds=appraisal.SEEDS, design=Design(), resume=False):
    records = []
    start = monotonic()
    for seed in seeds:
        path = out / f"{seed}.json.gz"
        if resume and path.exists():
            packet = load(path)
        else:
            models = load_policies(root, seed, device)
            packet = {
                "seed": seed,
                "design": asdict(design),
                "device": str(device),
                "torch": str(torch.__version__),
                "records": record(models, design, device),
            }
        report = check(packet, design, seed)
        if not (resume and path.exists()):
            save(path, packet)
        records.append(report)
        print(
            seed,
            {k: round(v, 4) for k, v in differences(report["values"]).items()},
            "s",
            round(monotonic() - start, 2),
            flush=True,
        )
    save(
        out / "summary.json",
        {
            "design": asdict(design),
            "pilot": PILOT,
            "seeds": seeds,
            "records": records,
            "summary": summarize(records),
        },
    )


def audit(out):
    meta = load(out / "summary.json")
    if (
        meta["pilot"] != PILOT
        or not meta["seeds"]
        or len(set(meta["seeds"])) != len(meta["seeds"])
    ):
        raise ValueError("Unexpected or duplicated seed")
    design = Design(**meta["design"])
    records = [
        check(load(out / f"{seed}.json.gz"), design, seed) for seed in meta["seeds"]
    ]
    if meta["records"] != records or meta["summary"] != summarize(records):
        raise ValueError(
            "Results disagree with individual intake and memory measurements"
        )
    return len(records)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("results/appraisal/policies"))
    p.add_argument("--out", type=Path, default=Path("runs/addressing"))
    p.add_argument("--seeds", nargs="+", type=int, default=appraisal.SEEDS)
    p.add_argument("--device", default="cpu")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--audit", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(2)
    if not args.audit:
        study(args.root, args.out, args.device, seeds=args.seeds, resume=args.resume)
    print("Verified", audit(args.out), "memory transplant ensembles.")
