"""Which visitor makes first contact with a free-moving body?"""

import argparse
from pathlib import Path

from alife.experiments.archive import load
from tools.figures import BLUE, GRAY, ORANGE, TEAL, VIOLET, finish, paired_row, panels


def plot(root):
    data = load(root / "summary.json")
    fig, (ax, switches, appearance) = panels(
        "Experience can change who reaches a creature first",
        (
            "First contact with a vulnerable body",
            "Same scene, opposite histories",
            "How well must the visitor match?",
        ),
        width=19,
        height=6.3,
        left=0.091,
        space=0.5,
        bottom=0.22,
    )
    for a in (ax, appearance):
        a.axvline(0, color=GRAY, lw=0.9)
        a.set(
            xlabel="Feeder first − injurer first (percentage points)",
            xlim=(-106, 106),
            xticks=range(-100, 101, 50),
        )
    labels = (
        ("same", "Same appearance", TEAL),
        ("mixed", "Injury with food", TEAL),
        ("shared", "Look alike", GRAY),
        ("novel", "Both unfamiliar", GRAY),
        ("blocked", "Block recall", VIOLET),
        ("exchange", "Swap memories", ORANGE),
        ("switched", "Swap looks", ORANGE),
    )
    rows = list(range(len(labels)))[::-1]
    for row, (key, _, color) in zip(rows, labels, strict=True):
        paired_row(ax, data, f"straight.frail.{key}.score", row, color, scale=100)
    ax.set(
        yticks=rows,
        yticklabels=[t for _, t, _ in labels],
        ylim=(-0.5, len(labels) - 0.5),
    )
    cases = (
        ("same", "Same appearance"),
        ("shared", "Look alike"),
        ("blocked", "Block recall"),
        ("switched", "Swap looks"),
    )
    for row, (key, _) in enumerate(reversed(cases)):
        for offset, metric, label, color, marker in (
            (0.19, "both_meal", "Feeder first both times", TEAL, "o"),
            (-0.19, "both_injury", "Injurer first both times", ORANGE, "s"),
        ):
            paired_row(
                switches,
                data,
                f"straight.frail.{key}.{metric}",
                row + offset,
                color,
                marker=marker,
                scale=100,
                spread=0.12,
                label=label if row == 0 else None,
            )
    switches.set(
        yticks=range(4),
        yticklabels=[t for _, t in reversed(cases)],
        xlim=(-4, 104),
        xticks=range(0, 101, 25),
        xlabel="Pairs where the visitor changes sides (%)",
        ylim=(-0.46, 3.46),
    )
    switches.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.22),
        frameon=False,
        ncol=2,
        fontsize=9.7,
        handletextpad=0.3,
        columnspacing=0.9,
    )
    tests = (
        ("same", "Unchanged"),
        ("close", "0.95 cosine"),
        ("changed", "0.80 cosine"),
        ("novel", "0.00 cosine"),
    )
    for row, (key, _) in enumerate(reversed(tests)):
        for offset, need, label, color, marker in (
            (0.19, "frail", "Vulnerable", TEAL, "o"),
            (-0.19, "hungry", "Hungry", BLUE, "^"),
        ):
            paired_row(
                appearance,
                data,
                f"straight.{need}.{key}.score",
                row + offset,
                color,
                marker=marker,
                scale=100,
                spread=0.12,
                label=label if row == 0 else None,
            )
    appearance.set(
        yticks=range(4), yticklabels=[t for _, t in reversed(tests)], ylim=(-0.46, 3.46)
    )
    finish(
        fig,
        root / "visitors.png",
        "Straight approaches  ·  1,024 paired situations per brain  ·  Empty circles show seven follow-ups. Solid symbols give their means with pointwise 95% intervals. Both misses and ties count.",
        legend=appearance,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("results/visitors"))
    plot(parser.parse_args().root)
