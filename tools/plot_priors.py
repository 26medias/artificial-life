"""Cross learned environmental regularities with stored-state interventions."""

import argparse
import json
from pathlib import Path

from tools.figures import BLUE, GRAY, ORANGE, TEAL, dots, finish, panels

LAWS = (
    ("balanced", "Balanced", TEAL, "o"),
    ("independent", "Independent", BLUE, "s"),
    ("clustered", "Clustered", ORANGE, "D"),
)


def plot(test, exchanges, path):
    fig, (a, b, c) = panels(
        "What does an injury predict?",
        (
            "Contact after one outcome",
            "Contact after four outcomes",
            "Source of the novel response",
        ),
        space=0.32,
    )
    for ax in (a, b, c):
        ax.axhline(0, color=GRAY, ls="--", lw=0.95)
    for i, (key, label, color, marker) in enumerate(LAWS):
        records = [r["probes"]["intact"] for r in test["records"] if r["prior"] == key]
        for j, kind in enumerate(("familiar", "novel")):
            values = [r[kind]["contact"]["difference"] for r in records]
            dots(
                a,
                j + 0.18 * (i - 1),
                values,
                color,
                marker,
                label=label if j == 0 else None,
            )
        matched = [r["different_counts"]["contact"]["difference"] for r in records]
        dots(b, i, matched, color, marker, spread=0.12)
        group = [
            r["delays"]["8"]["novel"]["contact"]["terms"]
            for r in exchanges["records"]
            if r["prior"] == key
        ]
        for j, source in enumerate(
            ("association", "recurrent", "plastic", "regulator")
        ):
            effects = [v[source]["mean"] for v in group]
            dots(c, j + 0.21 * (i - 1), effects, color, marker, spread=0.04)
    a.set(
        xticks=[0, 1],
        xticklabels=["Familiar", "New"],
        xlim=(-0.45, 1.45),
        ylim=(-1.13, 1.13),
        ylabel="After gain − after injury",
    )
    b.set(
        xticks=[0, 1, 2],
        xticklabels=[t[1] for t in LAWS],
        xlim=(-0.55, 2.55),
        ylabel="Gain repeats − injury repeats",
    )
    b.margins(y=0.19)
    c.set(
        xticks=[0, 1, 2, 3],
        xticklabels=[
            "Stored\ncue",
            "Working\nstate",
            "Fast\nweights",
            "Endocrine\nstate",
        ],
        xlim=(-0.47, 3.47),
        ylim=(-1.13, 1.13),
        ylabel="Effect of switching one state",
    )
    finish(
        fig,
        path,
        "Differences in probability of contact. Positive values favor the first history. "
        "The middle panel averages six orders with identical gain and injury sequences.",
        legend=a,
        columns=3,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--test", type=Path, default=Path("results/priors/summary.json"))
    p.add_argument(
        "--exchanges",
        type=Path,
        default=Path("results/priors/transplants/summary.json"),
    )
    p.add_argument("--out", type=Path, default=Path("results/priors/assignments.png"))
    args = p.parse_args()
    plot(
        json.loads(args.test.read_text()),
        json.loads(args.exchanges.read_text()),
        args.out,
    )
