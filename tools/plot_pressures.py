"""Travel, movement of an optical perturbation and survival measured separately."""

import argparse
from pathlib import Path

import numpy as np

from alife.experiments.apparent_turn import Probe
from alife.experiments.archive import load
from tools.figures import BLUE, GRAY, INK, ORANGE, TEAL, VIOLET, dots, finish, panels


def compare(root):
    summary = load(root / "evaluation/main/summary.json")
    runs = [summary["fits"][str(s)] for s in summary["seeds"][1:]]

    def measured(condition, key):
        return np.array([r[condition]["metrics"][key] for r in runs])

    fig, (conditions, joined, alive) = panels(
        "When does a group travel together?",
        (
            "Components of close travel",
            "How often is the group connected?",
            "Survival under both risks",
        ),
        width=16.7,
        height=5.6,
        left=0.057,
        space=0.32,
        bottom=0.265,
    )
    labels = ["Aligned", "Close", "Moving", "All three"]
    for i, (key, label, color) in enumerate(
        (
            ("capture", "Capture", BLUE),
            ("starve", "Hunger", ORANGE),
            ("both", "Both", TEAL),
        )
    ):
        values = [
            100 * measured(key, "absent." + k).mean()
            for k in ("aligned", "close", "moving", "joint")
        ]
        conditions.bar(
            np.arange(4) + (i - 1) * 0.26, values, width=0.24, label=label, color=color
        )
    conditions.grid(axis="x", visible=False)
    conditions.set(
        xticks=range(4),
        xticklabels=labels,
        ylim=(0, 119),
        yticks=range(0, 101, 20),
        xlabel="Movement without a hunter",
        ylabel="Measured time (%)",
    )
    conditions.legend(
        loc="upper center",
        frameon=False,
        ncol=3,
        fontsize=9.3,
        columnspacing=1.35,
        handlelength=1.5,
    )
    for i, (key, label, color) in enumerate(
        (("joint", "Close travel", TEAL), ("joint_connected", "Also connected", VIOLET))
    ):
        values = 100 * measured("both", "absent." + key)
        joined.bar(
            np.arange(len(runs)) + (i - 0.5) * 0.365,
            values,
            color=color,
            label=label,
            width=0.34,
        )
    joined.grid(axis="x", visible=False)
    joined.set(
        xticks=range(len(runs)),
        xticklabels=[str(seed)[-3:] for seed in summary["seeds"][1:]],
        xlabel="Search (last three digits)",
        ylabel="Measured time (%)",
        ylim=(0, 119),
        yticks=range(0, 101, 20),
    )
    joined.legend(loc="upper center", ncol=2, fontsize=9.3, frameon=False)
    trials = ("both", "scrambled", "masked", "occluded")
    outcomes = np.array([measured(key, "short.ticks") for key in trials])
    for y in outcomes.T:
        alive.plot(range(len(y)), y, color=GRAY, alpha=0.44, lw=1.1)
    for i, (y, color) in enumerate(
        zip(outcomes, (TEAL, BLUE, ORANGE, VIOLET), strict=True)
    ):
        alive.scatter(
            np.full(len(y), i), y, lw=1.1, facecolor="white", edgecolor=color, zorder=3
        )
    alive.plot(
        range(len(trials)), outcomes.mean(1), color=INK, marker="D", lw=2.3, zorder=4
    )
    alive.grid(axis="x", visible=False)
    alive.set(
        xticks=range(len(trials)),
        xticklabels=["Normal", "Scramble", "Mask", "Adapted"],
        xlabel="Peer optics during pursuit",
        ylabel="Time alive per body (ticks)",
        xlim=(-0.38, 3.38),
    )
    finish(
        fig,
        root / "pressures.png",
        "Seven searches. Close travel requires simultaneous agreement, proximity and sustained motion. Connectivity requires a group of at least 11. Survival uses a separate test with a hunter. Diamonds show means.",
    )


def turns(root):
    summary = load(root / "turn/summary.json")
    reports = [summary["fits"][str(seed)]["metrics"] for seed in summary["followup"]]
    fig, (initial, indirect, source) = panels(
        "Does one apparent turn affect bodies outside the original line of sight?",
        (
            "All other bodies at step 1",
            "Bodies with no initial view",
            "The original source",
        ),
        width=16.2,
        height=5.65,
        left=0.071,
        bottom=0.266,
        space=0.34,
    )
    initial.axhline(0, color=GRAY, ls=":", lw=1.1)
    initial.grid(axis="x", visible=False)
    for i, (key, color) in enumerate(
        (("both", TEAL), ("capture", BLUE), ("starve", ORANGE))
    ):
        x = [row[key + ".peers.signed"][0] for row in reports]
        dots(initial, i, x, color, spread=0.135)
    initial.set(
        xticks=range(3),
        xticklabels=["Both", "Capture", "Hunger"],
        xlim=(-0.35, 2.35),
        ylabel="Signed response",
        xlabel="Risk during selection",
    )
    steps = Probe().steps
    for axis, group in ((indirect, "indirect"), (source, "source")):
        for key, label, color, style, marker in (
            ("both", "Ordinary sight", TEAL, "-", "o"),
            ("blanked", "Mask after step 1", VIOLET, "--", "s"),
        ):
            result = summary["intervals"]["estimates"][f"{key}.{group}.magnitude"]
            lo, hi = np.asarray(result["percentiles"]).T
            axis.fill_between(steps, lo, hi, color=color, alpha=0.12, linewidth=0)
            axis.plot(
                steps,
                result["mean"],
                lw=2.2,
                ls=style,
                marker=marker,
                ms=4.7,
                color=color,
                label=label,
            )
        axis.set_xscale("log", base=2)
        axis.set(
            xticks=steps,
            xticklabels=steps,
            ylabel="Response magnitude",
            xlabel="Steps since intervention",
            ylim=(0, None),
        )
        axis.legend(loc="upper left", fontsize=9.2, frameon=False)
    finish(
        fig,
        root / "turn/response.png",
        "One displayed velocity changes for a single observation. A value of one matches the length of that change in heading. Symbols on the left show six searches and means. Bands give 95% intervals.",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("results/pressures"))
    root = parser.parse_args().root
    compare(root)
    turns(root)
