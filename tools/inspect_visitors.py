"""Post hoc checks on early steering and unopposed returns in the visitor assay."""

import argparse
from pathlib import Path

import torch

from alife.analysis import visitors as a
from alife.analysis.measurements import decode, encode
from alife.experiments import visitors as e
from alife.experiments.archive import load, save

ARMS = ("same", "mixed", "blocked")
EARLY = 3
STRAIGHT = "straight"


def shape(n):
    return torch.Size((len(a.NEED), len(ARMS), 2, a.v.STEPS, n))


def pairs(raw, n):
    dims = (len(a.v.PATHS), len(a.NEED), len(a.ARMS), 2, a.v.STEPS, n)
    all_commands = decode(raw, torch.Size(dims))
    codes = all_commands[a.v.PATHS.index(STRAIGHT)][:, [a.ARMS.index(k) for k in ARMS]]
    if codes.shape != shape(n):
        raise ValueError("Unexpected joint command shape")
    return codes


@torch.inference_mode()
def solos(brain, case):
    memories = {
        (arm, k): a.prepare(brain, case, k, mixed=arm == "mixed")
        for k in (0, 1)
        for arm in ("same", "mixed")
    }
    runs = []
    for only in (0, 1):
        codes = []
        for need in a.NEED:
            for arm in ARMS:
                for k in (0, 1):
                    memory = memories["mixed" if arm == "mixed" else "same", k]
                    codes.append(
                        a.return_path(
                            brain, case, memory, arm, need, STRAIGHT, only=only
                        )
                    )
        runs.append(encode(torch.stack(codes).view(shape(case.count)).cpu()))
    return runs


def components(codes, case):
    """Fraction of each full step along the trajectory toward column zero."""
    if EARLY * (a.v.SPEED + a.v.THRUST) >= a.v.DISTANCE - a.v.RADIUS - a.v.DISC:
        raise ValueError("Early movements must precede every possible contact")
    actions = codes[..., :EARLY, :]
    if not ((actions >= 1) & (actions <= 9)).all():
        raise ValueError("Expected motor commands before any contact")
    moves = a.motors("cpu")[actions - 1]
    return (moves * case.axis[:, 0]).sum(-1) / a.v.THRUST


def projected(codes, case):
    return components(codes, case).mean(-2)


def reversals(together, case):
    """Check whether opposite movements cancel within the first three steps."""
    codes = pairs(together, case.count)[a.NEED.index("frail"), ARMS.index("same")]
    axial = components(codes, case)
    changed = (axial.amin(-2) < 0) & (axial.amax(-2) > 0)
    return float(axial.abs().mean()), float(changed.double().mean())


def inspect(together, runs, case):
    """Rebuild both paths. A lone injury is scored toward that visitor."""
    if len(runs) != 2:
        raise ValueError("Repeat with each visitor alone")
    main = pairs(together, case.count)
    a.contacts_at_first_hit(main.unsqueeze(0), case, (STRAIGHT,))
    projection = projected(main, case)
    sign = torch.tensor([1, -1])[:, None]
    metrics = {"together.toward_meal": (projection * sign).mean((-2, -1))}
    contacts = []
    forward = []
    for k, record in enumerate(runs):
        codes = decode(record, shape(case.count))
        hit = a.contacts_at_first_hit(codes.unsqueeze(0), case, (STRAIGHT,), only=k)[0]
        contacts.append((hit == k + 1).double())
        forward.append(projected(codes, case) * (1 - 2 * k))
    for role, label in enumerate(("meal", "injury")):
        for metric, values in (("contact", contacts), ("toward", forward)):
            metrics[f"{label}.{metric}"] = torch.stack(
                [v[:, :, k ^ role] for k, v in enumerate(values)]
            ).mean((0, -1))
    return {
        f"{need}.{arm}.{metric}": float(v[i, j])
        for i, need in enumerate(a.NEED)
        for j, arm in enumerate(ARMS)
        for metric, v in metrics.items()
    }


def study(
    root,
    *,
    device="cpu",
    policies=e.POLICIES,
    models=e.r.ROOT,
    audit=False,
    reproduce=False,
):
    summary = {}
    for policy in e.SEEDS:
        path = root / "alone" / f"{policy}.json.gz"
        original = load(root / f"{policy}.json.gz")
        cfg = e.settings(policy, e.COUNT, policies, models)
        if original["settings"] != cfg:
            raise ValueError("Need the corresponding visitor test")
        case = a.v.draw(cfg["seed"], cfg["worlds"])
        if audit or reproduce:
            data = load(path)
            if data["settings"] != cfg:
                raise ValueError("Settings changed for single return")
            runs = data["solos"]
        if not audit:
            brain = e.r.read(policies, "buffered", policy, root=models).to(device)
            new = solos(brain, case.to(device))
            if reproduce and runs != new:
                raise ValueError("Single returns changed")
            runs = new
        row = inspect(original["commands"], runs, case)
        magnitude, change = reversals(original["commands"], case)
        print(policy, "unsigned", round(magnitude, 6), "changed", round(change, 6))
        if not audit and not reproduce:
            save(
                path,
                {
                    "settings": cfg,
                    "solos": runs,
                    "device": str(device),
                    "torch": str(torch.__version__),
                },
            )
        summary[str(policy)] = row
        print(
            policy,
            *[
                round(row[f"frail.same.{k}"], 4)
                for k in (
                    "together.toward_meal",
                    "meal.toward",
                    "injury.toward",
                    "meal.contact",
                    "injury.contact",
                )
            ],
            flush=True,
        )
    path = root / "alone" / "summary.json"
    if audit or reproduce:
        if load(path) != summary:
            raise ValueError("Changed early movement estimates")
    else:
        save(path, summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("results/visitors"))
    parser.add_argument("--policies", type=Path, default=e.POLICIES)
    parser.add_argument("--models", type=Path, default=e.r.ROOT)
    parser.add_argument("--device", default="cpu")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--audit", action="store_true")
    modes.add_argument("--reproduce", action="store_true")
    torch.set_num_threads(2)
    study(**vars(parser.parse_args()))
