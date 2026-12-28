"""Plot all trained controllers, ordered partner swaps and physical transfer."""

import argparse
from pathlib import Path

import numpy as np
from matplotlib.colors import LinearSegmentedColormap

from alife.experiments.archive import load
from alife.experiments.signaling import SEEDS
from tools.figures import BLUE, GRAY, ORANGE, TEAL, VIOLET, dots, finish, panels


def plot(root):
    rows = load(root / "evaluation/summary.json")["records"]

    def case(label):
        bank = {r["seed"]: r for r in rows if r["condition"] == label}
        return [bank[s] for s in SEEDS]

    fig, (a, b, c) = panels(
        "How far does a learned scent travel?",
        (
            "At the trained distance",
            "New partners at one cell",
            "Same controller, new distance",
        ),
        width=14.8,
        height=5.6,
        space=0.33,
        bottom=0.25,
    )
    for ax in (a, c):
        ax.axhline(0.5, color=GRAY, lw=1, ls="--")
        ax.set(ylim=(-0.045, 1.055), ylabel="Probability of beneficial intake")
    for i, (team, price, color, marker, name) in enumerate(
        (
            ("shared", "paid", TEAL, "o", "Shared, paid"),
            ("shared", "free", BLUE, "s", "Shared, free"),
            ("own", "paid", ORANGE, "D", "Own, paid"),
            ("own", "free", VIOLET, "^", "Own, free"),
        )
    ):
        for d in (1, 2, 3):
            ys = [
                r["primary"]["coupled"]["neighbor"]["expected"]["mean"]
                for r in case(f"{team}-{d}-{price}")
            ]
            dots(
                a,
                d + (i - 1.5) * 0.183,
                ys,
                color,
                marker,
                label=name if d == 1 else None,
                spread=0.065,
            )
    a.set(xlabel="Separation in cells", xticks=[1, 2, 3], xlim=(0.48, 3.52))
    cross = np.array(
        [
            [r["partners"][str(other)]["neighbor"] for other in SEEDS]
            for r in case("shared-1-paid")
        ]
    )
    cmap = LinearSegmentedColormap.from_list(
        "success", ["#953d0e", "#fcf7ef", "#006d61"]
    )
    b.grid(False)
    b.imshow(cross, cmap=cmap, vmin=0, vmax=1)
    b.set(
        xticks=range(len(SEEDS)),
        xticklabels=SEEDS,
        yticks=range(len(SEEDS)),
        yticklabels=SEEDS,
        xlabel="Neighbor fit",
        ylabel="Exposed fit",
    )
    b.tick_params(labelsize=8)
    for (i, j), value in np.ndenumerate(cross):
        b.text(
            j,
            i,
            str(round(100 * value)),
            fontsize=7.9,
            ha="center",
            va="center",
            color="white" if abs(value - 0.5) > 0.285 else "#163539",
        )
    for d, color, marker in ((1, TEAL, "o"), (2, BLUE, "s"), (3, VIOLET, "^")):
        series = np.array(
            [
                [
                    r["transfer"]["distance"][str(x)]["neighbor"]["mean"]
                    for x in range(1, 7)
                ]
                for r in case(f"shared-{d}-paid")
            ]
        )
        c.plot(
            range(1, 7),
            series.mean(0),
            marker=marker,
            lw=2,
            color=color,
            label=f"Trained at {d}",
        )
    c.set(xlabel="Test separation in cells", xticks=range(1, 7), xlim=(0.8, 6.2))
    c.legend(loc="lower left", frameon=False)
    finish(
        fig,
        root / "transfer.png",
        "Every score is for the neighbor with no prior contact. Center shows percent success for each ordered pair. Center and right use shared return and a price of .008.",
        legend=a,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("results/signaling"))
    plot(parser.parse_args().root)
