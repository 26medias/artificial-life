"""Visualize sensory choices with physical and private costs in paired worlds."""

import argparse
from pathlib import Path

import numpy as np

from alife.experiments.archive import load
from tools.figures import BLUE, GRAY, ORANGE, TEAL, finish, panels

GROUPS = (
    ("intact", "Full senses", TEAL),
    ("no_image", "No image", ORANGE),
    ("sealed", "Sealed during learning", BLUE),
)


def individuals(root):
    data = load(root / "intact.json.gz")["values"]
    actors = np.array(data["scenes"]).reshape(-1, 4, 3)
    fig, axes = panels(
        "The population average hides different learned responses",
        ("At contact, distance 0.20", "Within one step, distance 0.33"),
        width=12.4,
        height=5.8,
        bottom=0.235,
        space=0.235,
        left=0.075,
    )
    for i, ax in enumerate(axes):
        take = actors[:, i, 0]
        approach = actors[:, i, 2]
        ax.axhline(0, color=GRAY, lw=1.25)
        ax.scatter(take, approach, s=11, alpha=0.34, c=TEAL, linewidths=0)
        order = np.argsort(take)
        groups = np.array_split(order, 10)
        ax.plot(
            [take[g].mean() for g in groups],
            [approach[g].mean() for g in groups],
            "o-",
            color=ORANGE,
            ms=5,
            lw=1.8,
        )
        ax.set(
            xlabel="Probability of a withdrawal command",
            xlim=(-0.02, 1.02),
            ylabel="Mean command toward the other body",
            ylim=(-1, 1),
        )
        print(
            "distance",
            i,
            "quartiles",
            np.quantile(take, [0.25, 0.5, 0.75]),
            "correlation",
            np.corrcoef(take, approach)[0, 1],
            "positive motor",
            int((approach > 0).sum()),
            "take > 0.5 by direction",
            int(((take > 0.5) & (approach > 0)).sum()),
            int(((take > 0.5) & (approach < 0)).sum()),
        )
    finish(
        fig,
        root / "individuals.png",
        "Each point is one of 1,536 learners tested in eight directions. Orange points average tenths ranked by withdrawal probability. Negative motion is away.",
    )


def plot(root):
    individuals(root)
    report = load(root / "summary.json")
    fig, (a, b, c) = panels(
        "When does it pay to take energy?",
        (
            "Probability of trying to take",
            "Motion toward the other body",
            "Consequences in fresh worlds",
        ),
        width=16.0,
        height=5.6,
        bottom=0.265,
        space=0.345,
        left=0.057,
    )
    b.axhline(0, color=GRAY, lw=1)
    c.axhline(0, color=GRAY, lw=1)
    for i, (case, label, color) in enumerate(GROUPS):
        source = load(root / (case + ".json.gz"))
        raw = np.array(source["values"]["scenes"]).mean(1)
        for ax, column, scale in ((a, 0, 100), (b, 2, 1)):
            scene = raw[..., column] * scale
            x = np.arange(4) + 0.045 * (i - 1)
            y = scene.mean(0)
            err = scene.std(0, ddof=1) / np.sqrt(len(scene))
            ax.errorbar(
                x, y, err, fmt="o-", lw=1.65, ms=4, color=color, label=label, capsize=3
            )
        for j, key in enumerate(("timing", "personal", "cost")):
            effect = report["effects"][case + "-" + key]
            scale = -1000 if key == "cost" else 1000
            x = j + 0.18 * (i - 1)
            lo, hi = sorted(scale * np.array(effect["percentiles"]))
            c.vlines(x, lo, hi, lw=1.75, color=color)
            c.scatter(x, scale * effect["mean"], s=37, color=color, zorder=3)
    for ax in (a, b):
        ax.set(
            xticks=range(4),
            xticklabels=["0.20", "0.33", "0.70", "1.40"],
            xlim=(-0.25, 3.25),
            xlabel="Distance between centers",
        )
    a.set(ylabel="Withdrawal command (%)", ylim=(-1, 60))
    b.set(ylabel="Mean command along bearing", ylim=(-0.14, 0.025))
    c.set(
        xticks=range(3),
        xticklabels=["Own vs\nshifted", "Own vs\nclosed", "Group vs\nall closed"],
        xlim=(-0.5, 2.5),
        ylabel="Change in net per tick × 1,000",
    )
    c.grid(axis="x", visible=False)
    finish(
        fig,
        root / "contact.png",
        "Each point averages 256 worlds. Left and middle show one standard error over worlds. Right shows paired 95% bootstrap intervals. Negative motion means withdrawal. All test pumps work.",
        legend=a,
        columns=3,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("results/exchange"))
    plot(p.parse_args().root)
