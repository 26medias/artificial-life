"""Read all inherited weights, verify both assays and describe movement subgroups."""

import argparse
from dataclasses import asdict
from pathlib import Path
from statistics import mean

import torch

from alife.experiments import dispersal as exp
from alife.experiments import evaluate_dispersal, focal_vision
from alife.experiments.archive import load, save


def lineages(root, attack, sight, placement):
    spec = exp.Selection()
    width = spec.habitat(attack).count
    rows = []
    for seed in exp.SEEDS:
        name = exp.tag(attack, sight, placement, seed)
        _, info = exp.read(root / "policies" / name)
        if info["selection"] != asdict(spec) or any(
            info[k] != v
            for k, v in (
                ("attack", attack),
                ("sight", sight),
                ("placement", placement),
                ("seed", seed),
            )
        ):
            raise ValueError("Mismatched selection")
        rows.append(torch.tensor(info["trajectory"]))
    log = torch.cat(rows, 1)
    return {
        "parents_per_generation": float(log[:, :, 2].double().mean()),
        "final_lineages": log[-1, :, 3].tolist(),
        "fraction_siblings": float(log[:, :, 4].double().mean())
        / (spec.groups * width * (width - 1)),
    }


def diagnostics(root):
    primary = load(root / "evaluation" / "summary.json")
    if (
        primary["seeds"] != list(exp.SEEDS)
        or primary["assay"] != asdict(evaluate_dispersal.Assay())
        or primary["selection"] != asdict(exp.Selection())
    ):
        raise ValueError("Expected the published assay")
    later = load(root / "focal" / "summary.json")
    result = {}
    for attack in (*exp.ATTACK, "drift"):
        for placement in exp.PLACEMENT:
            key = f"{attack}-{placement}"
            report = {"ancestry": lineages(root, attack, "intact", placement)}
            result[key] = report
            if attack == "drift":
                continue
            report["masked_ancestry"] = lineages(root, attack, "occluded", placement)
            movement = primary["summary"][attack]["by_placement"][placement]["usual"]
            distance = movement["nearest_distance"]["values"]
            agreement = movement["polarization"]["values"]
            near = [x < 0.35 for x in distance]
            aligned = [x > 0.9 for x in agreement]
            report.update(
                close=sum(near),
                aligned=sum(aligned),
                both=sum(a and b for a, b in zip(near, aligned, strict=True)),
            )
            effects = later[key]["effects"]
            for name, wanted in (("close_cases", True), ("other_cases", False)):
                if wanted not in near:
                    continue
                report[name] = {}
                for k in (
                    "192-all-minus-others-focal",
                    "192-alone-minus-none-focal",
                    "192-interaction",
                ):
                    sample = [
                        v
                        for a, v in zip(near, effects[k]["differences"], strict=True)
                        if a == wanted
                    ]
                    report[name][k] = {
                        "mean": mean(sample),
                        "positive": sum(x > 0 for x in sample),
                        "n": len(sample),
                    }
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("results/dispersal"))
    p.add_argument(
        "--write",
        action="store_true",
        help="Write the exploratory summary after verifying the trials.",
    )
    args = p.parse_args()
    torch.set_num_threads(2)
    evaluate_dispersal.audit(args.root / "evaluation")
    focal_vision.study(None, args.root / "focal", "cpu", verify=True)
    data = diagnostics(args.root)
    path = args.root / "diagnostics.json"
    if args.write:
        save(path, data)
    if data != load(path):
        raise ValueError("Exploratory summary differs from archived results")
    print("Verified selection, group assays and individual tests.")
