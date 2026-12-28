"""Replay the same near miss from both sides for two trained controllers."""

import argparse
from pathlib import Path

import torch

from alife.analysis.recording import save
from alife.experiments import passing
from examples.record_contact import update_catalog
from examples.record_escape import compare_paths, record_path

SEED = 165173


@torch.inference_mode()
def records(root=passing.ROOT, seed=SEED):
    probe = passing.Pass(passing.Assay(pairs=8, pair_seed=seed), "cpu")
    result = {}
    for fit in passing.SELECTED:
        actor = passing.e.read(root, "history", fit)
        panels = []
        for direction, side in (
            ("Positive offset", 0.245),
            ("Negative offset", -0.245),
        ):
            case = passing.Crossing(offset=side)
            _, frames = record_path(actor, probe, 0, case, extent=3.0)
            panels.append((direction, frames))
        item = compare_paths(
            f"Two passing paths · actor {fit}",
            *panels,
            elapsed=17,
            extent=3.0,
            note="Either path clears a resting body. The retinal images match at tick 17. Watch the next six steps.",
            selection=f"Fit {fit}, seed {seed}, first of eight trials. The two fits were chosen after the earlier one-sided test. Frequencies come from separate trials.",
        )
        item["landmarks"][-1] = [23, "Contact or clear"]
        a, b = item["panels"]
        if a["rings"][17][3:9] != b["rings"][17][3:9]:
            raise ValueError("A passing side changed the present image")
        item["guide"].insert(
            1,
            "Positive and negative offsets reflect the path about the line from the body to the surface at tick 17. Positive is toward the counterclockwise normal. Each path would clear a stationary body by .045. The material caused one injury on tick six.",
        )
        result[f"passing-{fit}.json"] = item
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("runs/passing-view"))
    p.add_argument("--root", type=Path, default=passing.ROOT)
    args = p.parse_args()
    torch.set_num_threads(2)
    catalog = []
    for name, item in records(args.root).items():
        save(args.out / name, item)
        catalog.append(
            {"file": name, "title": item["name"], "group": "Individual learning"}
        )
        for panel in item["panels"]:
            print(
                name,
                panel["title"],
                "at release",
                panel["frames"][17][1],
                "final",
                panel["frames"][-1][1],
            )
    update_catalog(args.out, catalog, "passing-")
