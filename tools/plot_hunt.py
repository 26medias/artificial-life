"""Compare outcomes against neural opponents with short and long sight."""

import argparse
from pathlib import Path

import numpy as np

from alife.experiments.archive import load
from tools.figures import BLUE, GRAY, ORANGE, TEAL, dots, finish, panels


def plot(root):
    data = load(root / "summary.json")
    fig, (a, b, c) = panels(
        "Can two-sided visual pursuit favor close travel?",
        (
            "Movement without a pursuer",
            "How much does vision help?",
            "Does the advantage transfer?",
        ),
        width=16.35,
        height=5.9,
        bottom=0.26,
        left=0.058,
        space=0.34,
    )
    a.axvspan(0.1, 0.35, ymin=0.9 / 1.025, ymax=1 / 1.025, color="#e5f3e8")
    a.axvline(0.35, lw=0.9, color=GRAY, ls="--")
    a.axhline(0.90, lw=0.9, color=GRAY, ls="--")
    a.set(
        xlim=(0.1, 0.95),
        ylim=(0, 1.025),
        xlabel="Mean nearest distance",
        ylabel="Mean heading agreement",
    )
    for arm, label, marker, color in (
        ("initial", "Initial", "x", GRAY),
        ("neutral", "Random ranks", "+", BLUE),
    ):
        trial = [r[arm] for r in data["fits"]["short"]]
        a.scatter(
            [t["nearest_distance"] for t in trial],
            [t["polarization"] for t in trial],
            s=34,
            c=color,
            marker=marker,
            label=label,
        )
    for side, (reach, label, color, marker) in enumerate(
        (("short", "Short reach", TEAL, "o"), ("long", "Long reach", ORANGE, "s"))
    ):
        rows = data["fits"][reach]
        a.scatter(
            [r["intact"]["nearest_distance"] for r in rows],
            [r["intact"]["polarization"] for r in rows],
            s=30,
            marker=marker,
            color=color,
            alpha=0.85,
            label=label,
        )

        def scores(case, key="hunter", rows=rows):
            return np.asarray([r[case][key] for r in rows])

        for j, arm in enumerate(("masked", "scrambled", "blind")):
            x = j + (side - 0.5) * 0.28
            dots(b, x, scores("intact") - scores(arm), color, marker, spread=0.078)
        for j, key in enumerate(("hunter", "other", "straight")):
            dots(
                c,
                j + (side - 0.5) * 0.28,
                scores("intact", key) - scores("blind", key),
                color,
                marker,
                spread=0.078,
            )
    for ax, labels in (
        (b, ["Mask\nnow", "Scramble\nmotion", "Trained\nmasked"]),
        (c, ["Familiar", "New", "Straight"]),
    ):
        ax.axhline(0, color=GRAY, ls="--", lw=1)
        ax.set(xticks=[0, 1, 2], xticklabels=labels, xlim=(-0.48, 2.48))
        ax.grid(axis="x", visible=False)
    b.set(ylabel="Ordinary vision minus control (ticks alive)")
    c.set(
        ylabel="Ordinary minus trained masked (ticks alive)",
        xlabel="Pursuer’s controller",
    )
    finish(
        fig,
        root / "pursuit.png",
        "The shaded corner marks close spacing and agreement. The full test also requires sustained movement. Each hollow circle represents a search, each filled symbol the mean.",
        legend=a,
        columns=4,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("results/hunt/evaluation"))
    plot(p.parse_args().root)
