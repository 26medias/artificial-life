"""Activity of evolving feedback circuits and the fate of matched families."""

import argparse
from pathlib import Path

from alife.experiments.archive import load
from tools.figures import BLUE, GRAY, ORANGE, TEAL, finish, paired_row, panels


def plot(root):
    data = load(root / "summary.json")
    fig, (magnitude, margin, effect) = panels(
        "Does it help to vary the value of a meal?",
        (
            "While the circuit evolves",
            "Fresh competition",
            "Effect of prior expression",
        ),
        width=17,
        height=5.5,
        left=0.113,
        space=0.45,
        bottom=0.24,
    )
    for axis in (magnitude, margin, effect):
        axis.axhline(1.5, lw=0.8, color=GRAY)
        axis.set_yticks(range(4), ["Steady", "Cyclic"] * 2)
        axis.set_ylim(-0.6, 3.6)
    magnitude.set_xlabel("Mean absolute change in reinforcement")
    for axis in (margin, effect):
        axis.axvline(0, color=GRAY, lw=1, ls="--")
    margin.set_xlabel("Intact minus removed (living bodies)")
    effect.set_xlabel("Active minus silent margin (bodies)")
    for y, mode in ((2, "latent"), (0, "immediate")):
        magnitude.text(
            -0.29,
            y + 0.5,
            mode.capitalize(),
            transform=magnitude.get_yaxis_transform(),
            rotation=90,
            weight="bold",
            va="center",
            ha="center",
        )
        for shift, regime in enumerate(("steady", "cycle")):
            row = y + shift
            base = f"{mode}.{regime}."
            paired_row(magnitude, data, base + "active.magnitude", row, TEAL)
            paired_row(effect, data, base + "active-silent.advantage", row, BLUE)
            for offset, source, color, marker in (
                (0.18, "active", TEAL, "o"),
                (-0.18, "silent", ORANGE, "s"),
            ):
                paired_row(
                    margin,
                    data,
                    base + source + ".advantage",
                    row + offset,
                    color,
                    marker=marker,
                    label=source.capitalize() + " in source" if row == 3 else None,
                    spread=0.13,
                )
    magnitude.set_xlim(left=0)
    finish(
        fig,
        root / "revaluation.png",
        f"The same weights pass to competitors except for the connections to regulation. Both source types express them during competition. Open circles show {data['units']} fits. Lines show paired 95% intervals.",
        legend=margin,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("results/revaluation"))
    plot(parser.parse_args().root)
