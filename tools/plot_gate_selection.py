"""Track mixed and uniform lineages after introducing a neural regulator."""

import argparse
from pathlib import Path

import numpy as np

from alife.experiments.archive import load
from tools.figures import GRAY, ORANGE, TEAL, dots, finish, panels

CONDITIONS = [("stable", "Stable", TEAL), ("changing", "Changing", ORANGE)]


def trajectories(root, report, hazard, assignment):
    observations = []
    for row in report["records"]:
        path = (
            root
            / str(row["seed"])
            / f"leaky-0.99-{hazard}-ordinary-{assignment}.json.gz"
        )
        series = load(path)["history"]
        ticks = [step["tick"] for step in series]
        size = np.array([step["size"] for step in series])
        active = np.array([step["traits"] for step in series])[..., 0]
        observations.append(np.stack((size, active), 0))
    return ticks, np.array(observations).mean((0, 3))


def plot(root):
    report = load(root / "summary.json")
    effects = report["effects"]
    fig, (a, b, c) = panels(
        "Who survives with a learned rate of forgetting?",
        (
            "Mixed founders in one field",
            "Final advantage in mixed worlds",
            "Uniform founders in separate fields",
        ),
        width=15.6,
        height=5.4,
        bottom=0.25,
        space=0.32,
        left=0.058,
    )
    b.axhline(0, color=GRAY, ls="--", lw=1)
    for i, (hazard, label, color) in enumerate(CONDITIONS):
        line = []
        for assignment in ("first", "second"):
            t, (total, active) = trajectories(root, report, hazard, assignment)
            line.append(2 * active - total)
        a.plot(t, np.mean(line, axis=0), color=color, label=label, lw=2.25)
        for j, comparison in enumerate(("leaky-0.99", "leaky-0.997", "direct-0.99")):
            scores = effects[f"{hazard}-ordinary-{comparison}"]["differences"]
            dots(b, j + 0.1 * (2 * i - 1), scores, color, spread=0.045)
        for assignment, style in (("all", "-"), ("none", "--")):
            t, (total, _) = trajectories(root, report, hazard, assignment)
            c.plot(t, total, color=color, lw=2, ls=style)
    for ax in a, c:
        ax.set(xticks=[0, 384, 768, 1152, 1536], xlim=(0, 1536), xlabel="Tick")
    a.set(ylabel="Regulated minus fixed bodies (0.99)", ylim=(-0.25, 10))
    b.set(
        xticks=[0, 1, 2],
        xticklabels=["Leaky\nvs 0.99", "Leaky\nvs 0.997", "Direct\nvs 0.99"],
        ylabel="Regulated minus fixed bodies",
        xlim=(-0.44, 2.44),
    )
    b.grid(axis="x", visible=False)
    c.set(ylabel="Living bodies per world", ylim=(0, 12.5))
    for style, label in (("-", "All leaky"), ("--", "All fixed at 0.99")):
        c.plot([], [], lw=2, color=GRAY, label=label, ls=style)
    c.legend(loc="lower right", frameon=False)
    finish(
        fig,
        root / "populations.png",
        "Each line averages 1,024 worlds per condition. Mixed worlds use reciprocal founder assignments. Small circles show individual fits, filled circles show means. Extinct worlds contribute zero.",
        legend=a,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("results/gate-selection"))
    plot(p.parse_args().root)
