"""Does an earlier need still change an approach when all current readings agree?"""

from __future__ import annotations

import argparse
import base64
import hashlib
import sys
from array import array
from dataclasses import asdict
from pathlib import Path
from time import monotonic

import torch

from alife.analysis import risk as archive
from alife.analysis import satiation as s
from alife.analysis.estimates import paired_blocks
from alife.core import Layout
from alife.experiments import evaluate_risk as evaluation
from alife.experiments import risk as r
from alife.experiments.archive import load, save
from alife.learning.risk import Course
from alife.spatial import circle

OUT = Path("runs/after-hunger")
TEST = evaluation.Design(offset=2000)
BOOT = 199201
CUES = ("injury", "harmless")
ARMS = {0: ("pool", "frames", "both"), 3: ("pool",)}
MAIN = "buffered.injury.change"


def encode_floats(values):
    """Retain the complete opening distribution as little-endian float32."""
    if values.dtype != torch.float32 or not values.isfinite().all():
        raise ValueError("Use finite float32 values")
    raw = array("f", values.flatten().tolist())
    if sys.byteorder != "little":
        raw.byteswap()
    return base64.b64encode(raw.tobytes()).decode("ascii")


def floats(data, shape):
    raw = array("f")
    raw.frombytes(base64.b64decode(data, validate=True))
    if sys.byteorder != "little":
        raw.byteswap()
    if len(raw) != shape.numel():
        raise ValueError("Unexpected number of opening measurements")
    x = torch.frombuffer(raw, dtype=torch.float32).view(shape)
    if not x.isfinite().all():
        raise ValueError("Nonfinite measurements")
    return x.double()


def record(trace, law):
    # Commands 0 through 8. A set fifth bit denotes a physical contact.
    paid = trace["food"]
    if not ((paid == 0) | (paid == law.food)).all():
        raise ValueError("This assay allows only one incoming surface")
    return {
        "commands": archive.encode((trace["action"] + 16 * (paid > 0)).cpu()),
        "probability": encode_floats(trace["probability"].cpu()),
    }


@torch.inference_mode()
def sample(course, brain, layout, seed, index):
    data, draws = s.schedule(course, layout, seed, index)
    result = {}
    for delay in s.DELAYS:
        state = s.prepare(course, brain, data, delay)
        if not delay:
            location = torch.cat(
                (
                    state.body["position"],
                    state.fields["surfaces.position"],
                    state.fields["surfaces.velocity"],
                ),
                -1,
            )
            result["scene"] = encode_floats(location[: layout.worlds].cpu())
        raw = {"pool": encode_floats(state.memory["pool"].cpu())}
        original = s.follow(course, brain, state, draws)
        raw["intact"] = record(original, course.law)
        for arm in ARMS.get(delay, ()):
            alternate = s.follow(course, brain, s.exchange(state, arm), draws)
            if arm == "both" or delay >= 3:
                s.verify_exchange(original, alternate)
            raw["exchange_" + arm] = record(alternate, course.law)
        result[str(delay)] = raw
    return result


def verify_motion(code, scene, geometry):
    """Independent reconstruction in the unwrapped contact neighborhood."""
    command = code & 15
    hit = code >= 16
    if (command > 8).any() or (code >= 32).any() or (hit.sum(-1) > 1).any():
        raise ValueError("Illegal movement or repeated contact")
    relative, velocity = geometry
    vectors = torch.cat((torch.zeros(1, 2), circle(8))).double()
    step = velocity[:, None, :] - scene.thrust * vectors[command]
    start = relative[:, None, :] + step.cumsum(-2) - step
    t = -(start * step).sum(-1) / step.square().sum(-1).clamp_min(1e-12)
    distance = (start + t.clamp(0, 1).unsqueeze(-1) * step).norm(dim=-1)
    clearance = distance - scene.radius - scene.disc
    available = hit.long().cumsum(-1) - hit.long() == 0
    # The actual world wraps positions stored as float32 on every step.
    if (clearance[hit] > 1e-5).any() or (clearance[available & ~hit] < -1e-5).any():
        raise ValueError("Recorded collision disagrees with reconstructed motion")
    return hit.any(-1).double()


def decode(raw, scene, geometry, n):
    if set(raw) != {"commands", "probability"}:
        raise ValueError("Missing response")
    code = archive.decode(raw["commands"], torch.Size((2, 2, n, 8)))
    hit = verify_motion(code, scene, geometry)
    p = floats(raw["probability"], torch.Size((2, 2, n, 9)))
    if (p < 0).any() or ((p.sum(-1) - 1).abs() > 1e-6).any():
        raise ValueError("Invalid action probabilities")
    return code, hit, p


def inspect(result, scene, worlds, mode):
    if set(result) != {"scene", *map(str, s.DELAYS)}:
        raise ValueError("Report every delay")
    start, disc, velocity = floats(result["scene"], torch.Size((worlds, 6))).split(
        2, -1
    )
    relative = scene.box.displacement(disc - start)
    distance = relative.norm(dim=-1)
    if (
        (distance < scene.launch - 1e-5).any()
        or (distance > (scene.launch**2 + scene.offset**2) ** 0.5 + 1e-5).any()
        or (velocity.norm(dim=-1) < scene.slow - 1e-6).any()
        or (velocity.norm(dim=-1) > scene.fast + 1e-6).any()
        or ((relative * velocity).sum(-1) >= 0).any()
    ):
        raise ValueError("Incorrect release or velocity")
    basis = (relative / distance.unsqueeze(-1)) @ circle(8).double().T
    geometry = (relative, velocity)
    curves = {}
    for delay in s.DELAYS:
        row = result[str(delay)]
        if set(row) != {
            "intact",
            "pool",
            *("exchange_" + k for k in ARMS.get(delay, ())),
        }:
            raise ValueError("Missing state exchange")
        level = floats(row["pool"], torch.Size((2, 2, worlds, 4)))
        if (level < 0).any() or (level > 1).any():
            raise ValueError("Invalid pre-choice concentration")
        code, hit, p = decode(row["intact"], scene, geometry, worlds)
        if mode == "unfelt" and any(not x[0].equal(x[1]) for x in (level, code, p)):
            raise ValueError("An unsensed treatment influenced the decision")
        delta = p[0] - p[1]
        values = {
            "hungry": hit[0],
            "frail": hit[1],
            "change": hit[0] - hit[1],
            "gain": hit[0] * (1 - hit[1]),
            "loss": hit[1] * (1 - hit[0]),
            "tv": delta.abs().sum(-1) * 0.5,
            "projection": (delta[..., 1:] * basis).sum(-1),
            "distance": (level[0] - level[1]).norm(dim=-1),
        }
        for k, x in values.items():
            for cue, y in zip(CUES, x, strict=True):
                curves.setdefault(cue + "." + k, []).append(y.mean())
        altered = {
            arm: decode(row["exchange_" + arm], scene, geometry, worlds)
            for arm in ARMS.get(delay, ())
        }
        if altered:
            alt, _, other = altered["both" if delay == 0 else "pool"]
            if not torch.equal(code.flip(0), alt) or not s.same_probabilities(
                p.flip(0), other
            ):
                raise ValueError("Counterpart actions or probabilities not reproduced")
        if delay == 0:
            flipped, mixed, mixed_policy = altered["pool"]
            alt, _, other = altered["frames"]
            if not torch.equal(alt, flipped.flip(0)) or not s.same_probabilities(
                other, mixed_policy.flip(0)
            ):
                raise ValueError("Opposite sides of the history exchange disagree")
            pool = ((hit[0] - mixed[0]) + (mixed[1] - hit[1])) * 0.5
            history = ((hit[0] - mixed[1]) + (mixed[0] - hit[1])) * 0.5
            if not torch.equal(pool + history, values["change"]):
                raise ValueError("Incomplete attribution")
            for cue, u, v in zip(CUES, pool, history, strict=True):
                curves[cue + ".pool_effect"] = [u.mean()]
                curves[cue + ".frame_effect"] = [v.mean()]
    return {k: torch.stack(x) for k, x in curves.items()}


def trial(
    out,
    seed,
    mode,
    *,
    policies=evaluation.POLICIES,
    root=r.ROOT,
    design=TEST,
    cfg=r.SCENE,
    law=r.LAW,
    fit=r.FIT,
    device="cpu",
    resume=False,
    audit=False,
    reproduce=False,
):
    if (
        seed not in r.SEEDS
        or mode not in r.MODES
        or sum((resume, reproduce, audit)) > 1
    ):
        raise ValueError("Use distinct fitted controllers and one archive operation")
    path = out / f"{mode}-{seed}.json.gz"
    source = policies / path.name
    scene = s.scene(cfg)
    settings = {
        "seed": seed,
        "mode": mode,
        "scene": asdict(scene),
        "law": asdict(law),
        "test": asdict(design),
        "delays": list(s.DELAYS),
        "common": list(s.COMMON),
        "treatments": [list(x) for x in s.EARLY],
        "source": hashlib.sha256(source.read_bytes()).hexdigest(),
    }
    model = r.read(policies, mode, seed, root=root, cfg=cfg, law=law, fit=fit)
    reuse = audit or reproduce or (resume and path.exists())
    if reuse:
        saved = load(path)
        if saved["settings"] != settings or len(saved["records"]) != design.batches:
            raise ValueError("Wrong policy, restoration or number of paired trials")
    if not reuse or reproduce:
        model.to(device)
        layout = Layout(design.worlds, 1, torch.device(device))
        course = Course(scene, law, device)
    reports = []
    rows = []
    for i in range(design.batches):
        if reuse and not reproduce:
            row = saved["records"][i]
        else:
            row = sample(course, model, layout, seed + design.offset, i)
            if reproduce and row != saved["records"][i]:
                raise ValueError("The exposure, private response or command changed")
        reports.append(inspect(row, scene, design.worlds, mode))
        rows.append(row)
    result = {k: torch.stack([x[k] for x in reports]).mean(0) for k in reports[0]}
    if not reuse:
        save(
            path,
            {
                "records": rows,
                "settings": settings,
                "torch": str(torch.__version__),
                "device": str(device),
            },
        )
    return result


def contrasts(fits):
    if set(fits) != set(r.MODES):
        raise ValueError("Missing a regulator comparison")
    result = {mode + "." + k: v for mode, row in fits.items() for k, v in row.items()}
    for mode, row in fits.items():
        result[mode + ".interaction"] = row["injury.change"] - row["harmless.change"]
    for key in fits["buffered"]:
        result["buffered-instant." + key] = fits["buffered"][key] - fits["instant"][key]
    return result


def study(out=OUT, *, modes=r.MODES, seeds=r.SEEDS, repeats=32768, **kwargs):
    if any(
        not used or len(used) != len(set(used)) or set(used) - set(known)
        for used, known in ((modes, r.MODES), (seeds, r.SEEDS))
    ):
        raise ValueError("Use distinct policy identities")
    fits = {}
    for seed in seeds:
        group = {}
        for mode in modes:
            start = monotonic()
            row = trial(out, seed, mode, **kwargs)
            group[mode] = row
            print(
                seed,
                mode,
                "injury",
                *[round(float(x), 6) for x in row["injury.change"]],
                "tv",
                round(float(row["injury.tv"][s.DELAYS.index(3)]), 6),
                "seconds",
                round(monotonic() - start, 2),
                flush=True,
            )
        if set(modes) == set(r.MODES):
            fits[seed] = contrasts(group)
    if set(fits) == set(r.SEEDS):
        result = paired_blocks(fits, r.SEEDS, development=1, seed=BOOT, repeats=repeats)
        result["delays"] = list(s.DELAYS)
        path = out / "summary.json"
        if kwargs.get("audit") or kwargs.get("reproduce"):
            if load(path) != result:
                raise ValueError("Reported effects disagree with the paired exchanges")
        else:
            save(path, result)
    return fits


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--root", type=Path, default=r.ROOT)
    parser.add_argument("--policies", type=Path, default=evaluation.POLICIES)
    parser.add_argument("--modes", nargs="+", choices=r.MODES, default=r.MODES)
    parser.add_argument(
        "--seeds", nargs="+", type=int, choices=r.SEEDS, default=r.SEEDS
    )
    parser.add_argument("--device", default="cpu")
    group = parser.add_mutually_exclusive_group()
    for flag in ("audit", "reproduce", "resume"):
        group.add_argument("--" + flag, action="store_true")
    torch.set_num_threads(2)
    study(**vars(parser.parse_args()))
