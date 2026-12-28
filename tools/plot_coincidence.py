"""Show cross-sense recall separately from using either sense on its own."""

import argparse
from pathlib import Path

import numpy as np

from alife.experiments.archive import load
from tools.figures import BLUE, GRAY, ORANGE, TEAL, dots, finish, panels


def plot(root):
    data = load(root / "summary.json")
    check = load(root / "controls" / "summary.json")
    fig, (left, mid, right) = panels(
        "Can smell retrieve a memory formed through sight?",
        (
            "Write and read a memory",
            "New probes and controls",
            "Change the return scene",
        ),
        width=16.5,
        height=5.55,
        space=0.305,
        left=0.057,
        bottom=0.27,
    )
    for name, color, marker, offset, label in (
        ("together", TEAL, "o", -0.115, "Synchronized"),
        ("shuffled", ORANGE, "s", 0.115, "Shuffled"),
    ):
        for i, key in enumerate(
            ("light.odor", "odor.light", "light.light", "odor.odor")
        ):
            values = [100 * r[name][key + ".correct"][0] for r in data["fits"]]
            dots(
                left, i + offset, values, color, marker, label=label if i == 0 else None
            )
    for i, (mode, color, marker) in enumerate(
        (("together", TEAL, "o"), ("independent", GRAY, "s"), ("reflected", BLUE, "^"))
    ):
        values = [100 * r[mode]["light.odor.correct"][0] for r in check["fits"]]
        dots(mid, i, values, color, marker)
    for ax in (left, mid):
        ax.axhline(50, color=GRAY, ls=":", lw=1.3)
        ax.set(ylim=(36, 83), ylabel="Correct effect (%)", yticks=[40, 50, 60, 70, 80])
        ax.grid(axis="x", visible=False)
    left.set(
        xticks=range(4),
        xticklabels=[
            "Light to\nodor",
            "Odor to\nlight",
            "Light to\nlight",
            "Odor to\nodor",
        ],
        xlim=(-0.5, 3.5),
    )
    mid.set(
        xticks=range(3),
        xticklabels=["Same\nscene", "Separate\nscenes", "Reflect\nodor keys"],
        xlim=(-0.5, 2.5),
    )
    order = [
        "alone",
        "near",
        "smaller",
        "ordinary",
        "flow",
        "crowded",
        "far",
        "foreign",
    ]
    labels = [
        "No clutter",
        "Near",
        "Small body",
        "Ordinary",
        "Flow",
        "Crowded",
        "Far",
        "Unrelated",
    ]
    x = 100 * np.array(
        [
            data["summary"]["estimates"]["together.light.odor.correct"]["mean"][
                data["cases"].index(k)
            ]
            for k in order
        ]
    )
    y = np.arange(len(order))
    right.axvline(50, color=GRAY, ls=":", lw=1.3)
    right.hlines(y, 50, x, lw=2, color=TEAL)
    right.scatter(x, y, color=TEAL, s=34, zorder=3)
    right.set(
        xlim=(44, 95),
        xticks=[50, 60, 70, 80, 90],
        yticks=y,
        yticklabels=labels,
        xlabel="Light to odor correct (%)",
        ylim=(len(y) - 0.55, -0.55),
    )
    right.grid(axis="y", visible=False)
    finish(
        fig,
        root / "coincidence.png",
        "Each fit uses 4,096 personal histories and two matched probes per history. Dotted lines show chance. The middle panel uses a second set of histories.",
        legend=left,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("results/coincidence/evaluation"))
    plot(**vars(p.parse_args()))
