"""What a private preference for the last three actions costs in a new body."""

import argparse
from pathlib import Path

import numpy as np

from alife.experiments.archive import load
from tools.figures import BLUE, GRAY, ORANGE, TEAL, finish, panels

CASES = (
    ("anchor", "Anchored, 25%"),
    ("stride", "Moving, 25%"),
    ("enough", "Anchored, 50%"),
    ("flow", "Food moves, 25%"),
    ("anchor3", "Anchored 3D, 25%"),
    ("stride3", "Moving 3D, 25%"),
)


def plot(root):
    study = load(root / "summary.json")
    scores = study["estimates"]
    fig, (weights, change, controls) = panels(
        "Learning whether to repeat an action",
        ("Three private weights", "Gain from learning", "Time alive under each rule"),
        width=16.8,
        height=5.9,
        left=0.117,
        bottom=0.25,
        space=0.17,
    )
    y = np.arange(len(CASES))[::-1]
    for ax in weights, change, controls:
        ax.set(yticks=y, ylim=(-0.7, 5.7))
        if ax is weights:
            ax.set_yticklabels([label for _, label in CASES])
        else:
            ax.tick_params(labelleft=False)
        if ax is not controls:
            ax.axvline(0, color=GRAY, ls="--", lw=1.1)
    weights.set_xlabel("Average weight while alive")
    change.set_xlabel("Steps gained vs frozen weights")
    controls.set_xlabel("Steps survived (of 192)")
    controls.set_xlim(0, 192)
    controls.set_xticks(range(0, 193, 48))
    for i, ((body, _), row) in enumerate(zip(CASES, y, strict=True)):
        flag = not i
        for j, color in enumerate((TEAL, BLUE, ORANGE)):
            item = scores[body + ".learn.weights"]
            offset = row + (1 - j) * 0.21
            weights.hlines(offset, *item["percentiles"][j], color=color, lw=1.4)
            weights.scatter(
                item["mean"][j],
                offset,
                color=color,
                s=30,
                marker=("o", "s", "^")[j],
                label=f"Lag {j + 1}" if flag else None,
                zorder=3,
            )
        key = body + ".learn-frozen.lifetime"
        raw = np.asarray(study["fits"][key])[len(study["development"]) :, 0]
        change.scatter(
            raw,
            row + np.linspace(-0.2, 0.2, len(raw)),
            s=26,
            facecolors="white",
            edgecolors=TEAL,
            lw=1.3,
            zorder=4,
        )
        change.hlines(row, *scores[key]["percentiles"][0], color=TEAL, lw=2.5, zorder=5)
        change.scatter(scores[key]["mean"][0], row, color=TEAL, s=37, zorder=6)
        for j, (mode, color) in enumerate(
            (("Learn", TEAL), ("Frozen", GRAY), ("Late", BLUE), ("Reverse", ORANGE))
        ):
            item = scores[f"{body}.{mode.lower()}.lifetime"]
            offset = row + (1.5 - j) * 0.18
            controls.hlines(offset, *item["percentiles"][0], color=color, lw=1.4)
            controls.scatter(
                item["mean"][0],
                offset,
                color=color,
                marker=("o", "s", "^", "D")[j],
                s=26,
                label=mode if flag else None,
                zorder=4,
            )
    weights.legend(
        loc="lower center",
        ncol=3,
        bbox_to_anchor=(0.5, -0.41),
        frameon=False,
        fontsize=9.5,
        handletextpad=0.35,
        columnspacing=1.2,
    )
    finish(
        fig,
        root / "motor-history.png",
        "Negative weights reduce the chance of repeating a command. Open circles show the follow-up fits. Lines give pointwise 95% intervals over these fits.",
        legend=controls,
        columns=4,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("results/motor-history"))
    plot(parser.parse_args().root)
