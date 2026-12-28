"""Plot mean forecasts for novel cue combinations and abrupt reversals."""

import argparse
from pathlib import Path

import numpy as np

from alife.experiments.archive import load
from tools.figures import BLUE, GRAY, ORANGE, TEAL, dots, finish, panels


def plot(root):
    data = load(root / "summary.json")
    means = data["means"]
    fig, (left, middle, right) = panels(
        "When appearance and speed disagree",
        (
            "Forecast after six contacts",
            "Changing which memories count",
            "When the outcomes reverse",
        ),
        bottom=0.26,
        width=15.8,
        height=5.8,
        left=0.06,
        space=0.25,
    )
    for ax in (left, middle, right):
        ax.axhline(0.5, lw=1, ls="--", c=GRAY)
        ax.set(ylim=(-0.025, 1.035), yticks=np.arange(0, 1.01, 0.25))
        ax.grid(axis="x", visible=False)
    left.set_ylabel("Probability assigned to the observed outcome")
    for ax, keys, ticks in [
        (
            left,
            ("single", "fixed", "adaptive"),
            ("One\ncomparison", "Four, equal\nweights", "Four, learned\nfrom events"),
        ),
        (
            middle,
            ("adaptive", "flat", "swapped"),
            ("Own\nscores", "Clear\nscores", "Exchange\nscores"),
        ),
    ]:
        for j, k in enumerate(keys):
            for i, (name, color, marker) in enumerate(
                [("Appearance", TEAL, "o"), ("Speed", ORANGE, "s")]
            ):
                values = [row[f"shuffled.crossed.{k}"][i] for row in data["fits"]]
                dots(
                    ax,
                    j + (i - 0.5) * 0.29,
                    values,
                    color,
                    marker,
                    label=name if j == 0 else None,
                    spread=0.074,
                )
        ax.set(xticks=np.arange(3), xticklabels=ticks, xlim=(-0.44, 2.44))
    n = data["assay"]["change"]
    t = np.arange(1, 2 * n + 1)
    right.axvspan(n + 0.5, 2 * n, color=BLUE, alpha=0.045)
    right.axvline(n + 0.5, color=GRAY, lw=1, ls=":")
    for key, color in (("material", TEAL), ("motion", ORANGE)):
        for mode, style in (("adaptive", "-"), ("fixed", "--")):
            right.plot(
                t,
                means[f"{key}.reversed.assigned.{mode}"],
                ls=style,
                lw=2.0 if mode == "adaptive" else 1.35,
                c=color,
            )
    right.text(n + 1.1, 0.58, "Reversal", color=GRAY, size=10)
    right.set(xticks=(1, 6, 12, 18, 24), xlabel="Contact number", xlim=(1, 2 * n))
    finish(
        fig,
        root / "forecasts.png",
        "Dots show eight fits and their means. Each color indicates the predictive cue. In the last panel solid lines use private scores and dashed lines use equal weights.",
        legend=left,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root", type=Path, default=Path("results/evidence/evaluation")
    )
    plot(parser.parse_args().root)
