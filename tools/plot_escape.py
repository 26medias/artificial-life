"""Show the tradeoff between avoiding an impact and causing a new one."""

import argparse
from pathlib import Path

from alife.experiments.archive import load
from tools.figures import GRAY, ORANGE, TEAL, dots, finish, panels


def plot(root):
    data = load(root / "summary.json")
    fig, (left, mid, right) = panels(
        "What a moving body learns after one injury",
        (
            "Contact on a repeat approach",
            "The path matters",
            "Return over 96 free decisions",
        ),
        width=15.6,
        height=5.5,
        bottom=0.26,
        left=0.062,
        space=0.34,
    )
    for n, (mode, label, color, marker) in enumerate(
        (
            ("history", "Four images", TEAL, "o"),
            ("snapshot", "Single image", ORANGE, "s"),
        )
    ):
        shift = (n - 0.5) * 0.25
        fits = [x[mode] for x in data["fits"]]
        for i, key in enumerate(
            (
                "approach.contact.gain",
                "approach.contact.harm",
                "no_binding.approach.contact.harm",
            )
        ):
            dots(
                left,
                i + shift,
                [100 * r[key] for r in fits],
                color,
                marker,
                label=label if i == 0 else None,
                spread=0.065,
            )
        for i, path in enumerate(("slow", "approach", "fast", "miss")):
            dots(
                mid,
                i + shift,
                [100 * r[f"{path}.contact.harm"] for r in fits],
                color,
                marker,
                spread=0.065,
            )
        for i, world in enumerate(("ordinary", "crowded", "inertia", "drift")):
            dots(
                right,
                i + shift,
                [r[f"free.{world}.net"] for r in fits],
                color,
                marker,
                spread=0.065,
            )
    for ax in (left, mid, right):
        ax.grid(axis="x", visible=False)
    for ax in (left, mid):
        ax.set(ylim=(-4, 104), ylabel="Trials with contact (%)")
    left.set(
        xticks=range(3),
        xticklabels=["After gain", "After injury", "After injury\nstores off"],
        xlim=(-0.48, 2.48),
    )
    mid.set(
        xticks=range(4),
        xticklabels=["Slow", "Usual", "Fast", "Near miss"],
        xlim=(-0.46, 3.46),
    )
    right.set(
        xticks=range(4),
        xticklabels=["Usual", "Crowded", "Inertia", "Drift"],
        xlim=(-0.46, 3.46),
        ylabel="Gain minus injury and effort cost",
    )
    right.axhline(0, lw=1, color=GRAY)
    finish(
        fig,
        root / "escape.png",
        "Open points show individual fits. Solid symbols show means. The middle panel follows an injury. Only the near miss would clear a resting body. Both actors have working memory.",
        legend=left,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("results/escape/evaluation"))
    plot(**vars(parser.parse_args()))
