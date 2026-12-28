"""When does remembering what follows a movement help?"""

import argparse
from pathlib import Path

from alife.experiments.archive import load
from tools.figures import BLUE, GRAY, ORANGE, TEAL, finish, paired_row, panels


def plot(root):
    data = load(root / "summary.json")
    fig, (time, hit, errors) = panels(
        "Learning a route before the need arises",
        (
            "Plane with distinct textures",
            "Benefit of planning",
            "Records used at a different site",
        ),
        width=15.5,
        height=5.4,
        space=0.39,
        bottom=0.24,
    )
    for policy, label, marker, color in (
        ("plan", "Plan", "o", TEAL),
        ("immediate", "One step", "s", BLUE),
        ("rewired", "Rewired", "^", ORANGE),
        ("random", "Random", "x", GRAY),
    ):
        row = data["estimates"][f"plane.distinct.{policy}.success"]
        steps = range(1, len(row["mean"]) + 1)
        lo, hi = zip(*row["percentiles"], strict=True)
        time.fill_between(
            steps, [100 * x for x in lo], [100 * x for x in hi], color=color, alpha=0.14
        )
        time.plot(
            steps,
            [100 * x for x in row["mean"]],
            color=color,
            label=label,
            marker=marker,
            ms=5,
            lw=2,
        )
    time.set(
        xlabel="Moves since the store emptied",
        ylabel="Refilled by this move (%)",
        ylim=(0, 104),
        xticks=steps,
    )
    time.legend(
        loc="upper left",
        frameon=False,
        fontsize=9,
        ncol=2,
        columnspacing=1.05,
        handlelength=1.4,
    )
    hit.axvline(0, ls="--", color=GRAY, lw=1)
    hit.set(xlabel="Plan minus one step (percentage points)", xlim=(-4, 55))
    errors.set(xlabel="Share of all exploration readings (%)", xlim=(-4, 92))
    for axis, key in ((hit, "plan-immediate.success"), (errors, "wrong")):
        axis.set_yticks([6, 3, 0], ["Plane", "Volume", "Network"])
        axis.set_ylim(-1.45, 7.45)
        for y in (1.5, 4.5):
            axis.axhline(y, color=GRAY, lw=0.6)
        for y, body in ((6, "plane"), (3, "volume"), (0, "network")):
            for offset, appearance, label, marker, color in (
                (0.56, "distinct", "Distinct textures", "o", TEAL),
                (-0.56, "repeated", "Four textures", "s", ORANGE),
            ):
                paired_row(
                    axis,
                    data,
                    f"{body}.{appearance}.{key}",
                    y + offset,
                    color,
                    scale=100,
                    spread=0.35,
                    marker=marker,
                    label=label if y == 6 else None,
                )
    finish(
        fig,
        root / "routes.png",
        "After 192 moves with full stores, the body has six moves to refill one. Open circles show the 12 fits. Lines and bands show paired 95% intervals.",
        legend=hit,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("results/routes"))
    plot(parser.parse_args().root)
