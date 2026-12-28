"""Separate the visual and chemical signatures from the body's earlier path."""

import argparse
from pathlib import Path

import numpy as np

from alife.experiments.archive import load
from tools.figures import BLUE, GRAY, TEAL, finish, panels


def plot(root):
    main = load(root / "summary.json")["main"]
    stats = main["contrasts"]["estimates"]
    fig, (left, right) = panels(
        "What makes an individual's own experience useful?",
        ("Exchange materials and paths", "Value of keeping the original map"),
        width=12.6,
        height=5.55,
        left=0.082,
        bottom=0.275,
        space=0.61,
    )
    left.grid(axis="x", visible=False)
    left.axhline(0, ls=":", color=GRAY, lw=1)
    x = np.arange(2)
    for cases, label, color, marker in (
        (("own", "signatures"), "Own signatures", TEAL, "o"),
        (("history", "donor"), "Donor signatures", BLUE, "s"),
    ):
        y = [main["means"]["night." + name][-1] for name in cases]
        left.plot(x, y, color=color, marker=marker, lw=2, ms=7, label=label)
        for i, p in enumerate(y):
            left.annotate(
                f"{p:+.3f}",
                (i, p),
                xytext=(0, 10),
                textcoords="offset points",
                ha="center",
                weight="bold",
                color=color,
            )
    left.set(
        xticks=x,
        xticklabels=["Own", "Donor"],
        xlim=(-0.2, 1.2),
        ylim=(-0.006, 0.105),
        ylabel="Net over 48 dark ticks",
        xlabel="Daylight history",
    )
    left.legend(loc="upper right", frameon=False, fontsize=9.2)
    choices = (
        ("history", "Change materials"),
        ("signatures", "Change history"),
        ("new_draws", "New action draws"),
        ("rotate", "Shift movements"),
        ("rest", "Force rest"),
        ("blind", "Hide feedback"),
    )
    right.axvline(0, color=GRAY, lw=1, ls=":")
    right.grid(axis="y", visible=False)
    for i, (arm, _) in enumerate(choices):
        v = stats["own_minus_" + arm]
        y = v["mean"][-1]
        lo, hi = v["percentiles"][-1]
        right.errorbar(
            y,
            i,
            xerr=[[y - lo], [hi - y]],
            fmt="o",
            lw=2,
            color=TEAL if i < 2 else BLUE,
            capsize=4,
        )
    right.set(
        yticks=np.arange(len(choices)),
        yticklabels=[name for _, name in choices],
        ylim=(len(choices) - 0.55, -0.55),
        xlim=(-0.016, 0.095),
        xlabel="Own net − alternative net in darkness",
    )
    finish(
        fig,
        root / "donors.png",
        "Each recipient keeps its own past contacts and starts the night in the same world. Bars show 95% intervals over seven motors with 2,048 lives each.",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("results/twilight/donors"))
    plot(**vars(parser.parse_args()))
