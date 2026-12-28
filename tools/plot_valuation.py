"""Evolving the value of changes in two reserves and an outflow."""

import argparse
from pathlib import Path

import numpy as np

from alife.experiments.archive import load
from tools.figures import BLUE, GRAY, ORANGE, TEAL, finish, paired_row, panels


def plot(root):
    data = load(root / "populations" / "summary.json")
    fig, (course, selection, net) = panels(
        "How much of a transfer counts as a loss?",
        (
            "Anchored, immediate, 30% renewal",
            "Does the offset increase?",
            "Does it cover the cost?",
        ),
        width=16.5,
        height=5.8,
        space=0.46,
        bottom=0.26,
        left=0.058,
    )
    ticks = data["ticks"]
    x = np.arange(len(ticks))
    course.set_xticks(x, ticks, rotation=25)
    course.axhline(0, ls="--", color=GRAY, lw=1)
    course.set(xlabel="Decisions", ylabel="Mean inherited weight")
    for k, label, color, marker in (
        ("fuel", "Energy", TEAL, "o"),
        ("integrity", "Integrity", ORANGE, "s"),
        ("export", "Transfer", BLUE, "^"),
    ):
        row = data["estimates"]["immediate.anchor.full.last_" + k]
        course.plot(x, row["mean"], marker=marker, color=color, label=label)
        course.fill_between(
            x, *np.asarray(row["percentiles"]).T, color=color, alpha=0.13
        )
    y = np.array([5.5, 4.5, 3.5, 2, 1, 0])
    for axis in (selection, net):
        axis.set_yticks(y, ["Fixed 30%", "Moving 30%", "Fixed 50%"] * 2)
        axis.set_ylim(-0.56, 6.1)
        axis.axvline(0, ls="--", lw=1, color=GRAY)
        axis.axhline(2.75, color=GRAY, lw=0.65)
    selection.set_xlabel("Transfer weight, full minus reserves")
    net.set_xlabel("Offset minus full compensation")
    for index, (mode, label) in enumerate(
        (("immediate", "Immediate"), ("latent", "Latent"))
    ):
        selection.text(
            -0.35,
            y[index * 3 + 1],
            label,
            rotation=90,
            transform=selection.get_yaxis_transform(),
            va="center",
            ha="center",
            weight="bold",
            size=10,
        )
        for j, body in enumerate(("anchor", "stride", "enough")):
            row = y[3 * index + j]
            base = f"{mode}.{body}."
            paired_row(selection, data, base + "full-reserves.last_export", row, BLUE)
            paired_row(net, data, base + "full.net_export", row, TEAL)
    finish(
        fig,
        root / "valuation.png",
        f"Fixed bodies stay in place. Both columns use the same row order. Open circles show {data['units']} fitted pairs. Filled points and bands show means and paired 95% intervals.",
        legend=course,
        columns=3,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("results/valuation"))
    plot(parser.parse_args().root)
