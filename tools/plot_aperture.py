"""Compare active measurements across training distributions and action prices."""

import argparse
from pathlib import Path

from alife.experiments.archive import load
from tools.figures import GRAY, ORANGE, TEAL, dots, finish, panels


def plot(root):
    data = load(root / "summary.json")
    fig, (left, mid, right) = panels(
        "When is a second view worth its price?",
        (
            "Clear pairs at a price of .03",
            "Loss saved by choosing the view",
            "How often the eye shifts",
        ),
        width=15.8,
        height=5.5,
        left=0.064,
        bottom=0.26,
        space=0.35,
    )
    mixtures = [
        ("ordinary", "Ordinary training", ORANGE, "s"),
        ("enriched", "With close calls", TEAL, "o"),
    ]
    for index, (mode, label, color, shape) in enumerate(mixtures):
        scores = [
            load(root / f"{mode}-{seed}.json.gz")["scores"]["0.03"]
            for seed in data["seeds"]
        ]
        shift = (index - 0.5) * 0.26
        for j, key in enumerate(("chosen", "uniform", "random_direction")):
            rates = [100 * r["clear"][key]["rank"] for r in scores]
            dots(
                left,
                j + shift,
                rates,
                color,
                shape,
                spread=0.068,
                label=label if j == 0 else None,
            )
        for j, key in enumerate(("center", "uniform", "permuted", "random_direction")):
            points = [fit[mode][f"0.03.mixture.{key}"] for fit in data["fits"]]
            dots(mid, j + shift, points, color, shape, spread=0.068)
        by_price = data["means"][mode]
        price = sorted(map(float, by_price))
        for group in ("mixture", "ordinary"):
            rates = [100 * by_price[str(x)][group]["chosen"]["movement"] for x in price]
            if group == "mixture":
                right.plot(price, rates, color=color, lw=2, marker=shape)
            else:
                right.plot(price, rates, color=color, lw=1.5, ls="--", alpha=0.7)
    for ax in (left, mid):
        ax.grid(axis="x", visible=False)
    left.set(
        xlim=(-0.48, 2.48),
        xticks=range(3),
        xticklabels=["Learned", "Always shift", "Random\nbearing"],
        ylim=(-3, 104),
        ylabel="Pairs ranked correctly (%)",
    )
    mid.axhline(0, color=GRAY, lw=1)
    mid.set(
        xlim=(-0.46, 3.46),
        xticks=range(4),
        xticklabels=["Stay", "Always\nshift", "Shuffled\nactions", "Random\nbearing"],
        ylabel="Priced loss of control minus learned",
    )
    right.set(
        xlim=(-0.004, 0.124),
        xticks=[0, 0.03, 0.06, 0.09, 0.12],
        ylim=(-3, 104),
        xlabel="Price per displacement",
        ylabel="Scenes with a second view (%)",
    )
    finish(
        fig,
        root / "aperture.png",
        "Small circles show individual fits. Always shift averages eight directions. Random bearing keeps the decision to move. Solid curves use the mixed test, dashed curves use ordinary scenes only.",
        legend=left,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("results/aperture/evaluation"))
    plot(**vars(p.parse_args()))
