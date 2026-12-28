"""Compare retention choices and replay each response to unexpected feedback."""

import argparse
from pathlib import Path

import numpy as np

from alife.experiments.archive import load
from tools.figures import BLUE, GRAY, INK, ORANGE, TEAL, dots, finish, panels


def plot(root):
    data = load(root / "summary.json")
    fits = data["fits"]
    names = ("direct", "leaky", "surprise", "tied", "constant", "full")
    labels = (
        "Immediate",
        "Gradual",
        "Surprise rule",
        "One rate",
        "Fixed rates",
        "Keep all",
    )
    fig, (left, mid, right) = panels(
        "What should a body forget?",
        (
            "Forecast error across all worlds",
            "After the signs reverse",
            "Cost of keeping the old response",
        ),
        height=5.7,
        width=15.8,
        left=0.086,
        bottom=0.255,
        space=0.35,
    )
    for j, mode in enumerate(names):
        values = np.array(fits[mode])[:, 0]
        color = TEAL if mode == "leaky" else BLUE if mode == "direct" else GRAY
        left.hlines(j, 0, values.mean(), color=color, lw=2)
        left.scatter(
            values,
            j + np.linspace(-0.16, 0.16, len(values)),
            s=17,
            facecolors="white",
            edgecolors=color,
        )
        left.scatter(values.mean(), j, color=color, s=48, zorder=4)
        left.text(
            max(0.46, values.max() + 0.03),
            j,
            f"{values.mean():.3f}",
            va="center",
            fontsize=10,
            color=INK,
        )
    left.set(
        yticks=np.arange(len(names)),
        yticklabels=labels,
        xlim=(0, 0.95),
        xticks=np.arange(0, 0.81, 0.2),
        ylim=(5.5, -0.6),
        xlabel="Mean log loss, lower is better",
    )
    left.grid(axis="y", visible=False)
    lives = [load(root / f"{seed}.json.gz")["measurements"] for seed in data["seeds"]]
    n = data["assay"]["boundary"]
    mid.axvspan(n + 0.5, 2 * n, alpha=0.045, color=TEAL)
    mid.axvline(n + 0.5, color=GRAY, lw=1, ls=":")
    for label, metric, color, shape in [
        ("Old records", "records", TEAL, "o"),
        ("Head scores", "scores", ORANGE, "s"),
    ]:
        for kind in ("reverse", "stable"):
            y = np.mean(
                [
                    life[f"{law}.{kind}"]["leaky"][metric]
                    for life in lives
                    for law in ("material", "motion")
                ],
                axis=0,
            )
            if kind == "reverse":
                mid.plot(np.arange(1, len(y) + 1), y, c=color, lw=2, marker=shape, ms=4)
            else:
                mid.plot(
                    np.arange(1, len(y) + 1), y, c=color, lw=1.6, ls="--", alpha=0.65
                )
        for j, which in enumerate(((1, 3), (2, 4))):
            values = np.asarray(fits[f"{metric}-leaky"])[:, which].mean(1)
            dots(
                right,
                j + (0.14 if metric == "scores" else -0.14),
                values,
                color,
                shape,
                label=label if j == 0 else None,
                spread=0.07,
            )
    mid.set(
        xlim=(10, 21),
        ylim=(0, 1.03),
        xticks=np.arange(10, 22, 2),
        xlabel="Contact number",
        ylabel="Fraction kept by the gradual regulator",
    )
    right.axhline(0, lw=1, c=GRAY)
    right.grid(axis="x", visible=False)
    right.set(
        xlim=(-0.5, 1.5),
        xticks=[0, 1],
        xticklabels=["Signs reverse", "Predictive cue changes"],
        ylabel="Extra log loss under replay",
    )
    finish(
        fig,
        root / "revision.png",
        "Open circles show individual training runs. The center panel compares a reversal at contact 13 with unchanged lives (dashed). The right panel replays one retention rate from those unchanged lives.",
        legend=right,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("results/revision/evaluation"))
    plot(**vars(p.parse_args()))
