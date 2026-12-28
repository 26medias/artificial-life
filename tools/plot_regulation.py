"""Show timed interventions and the fit dependence of the replay effects."""

import argparse
import json
from pathlib import Path

from tools.figures import BLUE, GRAY, ORANGE, TEAL, VIOLET, dots, finish, panels

GROUPS = (
    ("balanced", "Balanced", TEAL, "o"),
    ("latent", "Unanchored", BLUE, "s"),
    ("clustered", "Clustered", ORANGE, "D"),
    ("independent", "Independent", VIOLET, "^"),
)


def plot(data, path):
    fig, (a, b, c) = panels(
        "When does regulation matter?",
        (
            "Timing of suppression",
            "Swap the prior signals",
            "Transfer just working state",
        ),
        space=0.34,
    )
    a.axhline(0, color=GRAY, ls="--", lw=0.85)
    b.axhline(0, color=GRAY, ls="--", lw=0.85)
    c.plot([-0.45, 0.98], [-0.45, 0.98], ls="--", color=GRAY, lw=0.95)
    c.axvline(0, color=GRAY, alpha=0.5, lw=0.7)
    c.axhline(0, color=GRAY, alpha=0.5, lw=0.7)
    for i, (g, label, color, marker) in enumerate(GROUPS):
        values = [r["probes"]["novel"] for r in data["records"] if r["group"] == g]
        for j, case in enumerate(
            ("intact", "block_memory", "block_return", "block_before_memory_return")
        ):
            scores = [v[case]["contact"]["difference"] for v in values]
            dots(
                a,
                j + 0.175 * (i - 1.5),
                scores,
                color,
                marker,
                label=label if j == 0 else None,
                spread=0.04,
            )
        for j, case in enumerate(
            ("replay_within", "replay_twin", "replay_first", "replay_last")
        ):
            scores = [v[case]["change"]["contact"]["difference"] for v in values]
            dots(b, j + 0.175 * (i - 1.5), scores, color, marker, spread=0.04)
        for v in values:
            x = v["replay_twin"]["change"]["contact"]["difference"]
            y = v["working_only"]["change"]["contact"]["difference"]
            c.scatter(x, y, marker=marker, color=color, s=33, alpha=0.86, zorder=3)
    c.annotate(
        "Fit 523",
        (0.889, 0.887),
        (-57, -2),
        textcoords="offset points",
        fontsize=9,
        c=TEAL,
    )
    a.set(
        xticks=range(4),
        xticklabels=["Intact", "Ticks\n6–13", "Ticks\n14–27", "All\nticks"],
        xlim=(-0.5, 3.5),
        ylim=(-1.14, 1.14),
        ylabel="Benefit − injury contrast",
    )
    b.set(
        xticks=range(4),
        xticklabels=["Same\nsign", "Opposite\nsign", "First\ntwo", "Last\ntwo"],
        xlim=(-0.5, 3.5),
        ylim=(-0.47, 1.02),
        ylabel="Change in contact contrast",
    )
    c.set(
        xlim=(-0.45, 1.0),
        ylim=(-0.45, 1.0),
        xlabel="Change with opposite replay",
        ylabel="Change with working state alone",
    )
    finish(
        fig,
        path,
        "Tests use an unfamiliar material. Small symbols show individual fits. Large symbols show means. The diagonal marks equal changes in contact contrast.",
        legend=a,
        columns=4,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("results/regulation"))
    a = p.parse_args()
    plot(json.loads((a.root / "summary.json").read_text()), a.root / "timing.png")
