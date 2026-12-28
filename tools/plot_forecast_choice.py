"""Which memories the body trusts, and what the choice costs it."""

import argparse
from pathlib import Path

from alife.experiments.archive import load
from tools.figures import BLUE, GRAY, ORANGE, TEAL, finish, paired_row, panels


def plot(root):
    data = load(root / "summary.json")
    fig, axes = panels(
        "Choosing a memory by sensory prediction",
        (
            "Which memory won?",
            "Reached the nutrient",
            "Change from using current alone",
        ),
        width=16.8,
        height=6.1,
        left=0.069,
        space=0.39,
        bottom=0.22,
    )
    groups = (
        ("distinct", "Distinct"),
        ("intermediate", "Twelve"),
        ("repeated", "Four"),
        ("all", "All"),
    )
    first, second, third = axes
    for ax in axes:
        ax.set(ylim=(-1.5, 10.5))
        ax.set_yticks((9, 6, 3, 0), [title for _, title in groups])
        ax.axhline(1.5, color=GRAY, lw=0.8)
    first.set(xlim=(0, 100), xlabel="Selections by texture setting (%)")
    second.set(
        xlim=(-3, 103), xticks=[0, 25, 50, 75, 100], xlabel="Refilled in six moves (%)"
    )
    third.set(xlabel="Selected minus current (points)")
    third.axvline(0, color=GRAY, lw=1.2)
    for i, (setting, _) in enumerate(groups):
        row = 9 - 3 * i
        x = 0
        for name, label, color in (
            ("current", "Current", TEAL),
            ("reading", "Reading", BLUE),
            ("arrival", "Arrival", ORANGE),
        ):
            share = (
                data["estimates"][f"{setting}.selected.use.{name}"]["mean"][-1] * 100
            )
            first.barh(row, share, 1.88, left=x, color=color)
            if share >= 19:
                first.text(
                    x + share / 2,
                    row,
                    label,
                    ha="center",
                    va="center",
                    color="white",
                    fontsize=10,
                    weight="bold",
                )
            elif share >= 9:
                first.text(
                    x + share / 2,
                    row,
                    f"{share:.0f}%",
                    ha="center",
                    va="center",
                    color="white",
                    weight="bold",
                )
            x += share
        for offset, mode, label, color, marker in (
            (0.8, "selected", "Selected · 3 × 32 slots", BLUE, "o"),
            (0, "current", "Current · 32", TEAL, "s"),
            (-0.8, "large_arrival", "Arrival · 96", ORANGE, "^"),
        ):
            paired_row(
                second,
                data,
                f"{setting}.{mode}",
                row + offset,
                color,
                scale=100,
                marker=marker,
                label=label if not i else None,
            )
        for offset, body, marker in (
            (0.8, "plane", "o"),
            (0, "volume", "s"),
            (-0.8, "network", "^"),
        ):
            base = body if setting == "all" else f"{body}.{setting}"
            y = row + offset
            paired_row(
                third,
                data,
                f"{base}.selected-current",
                y,
                BLUE,
                scale=100,
                marker=marker,
            )
            third.text(-37.2, y, body.capitalize(), va="center", ha="left", fontsize=9)
    third.set_xlim(-38, 24)
    finish(
        fig,
        root / "forecast-choice.png",
        "Reading adds the previous sensation. Arrival also adds the command. Open circles show 12 fits. Solid symbols and lines show means and paired 95% intervals.",
        legend=second,
        columns=3,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("results/forecast-choice"))
    plot(parser.parse_args().root)
