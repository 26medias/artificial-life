"""Use the same scale in both sets of histories to show replication and attenuation."""

import argparse
from pathlib import Path

from alife.experiments.archive import load
from tools.figures import BLUE, GRAY, TEAL, finish, paired_row, panels


def plot(root, repeat):
    runs = [
        (load(p / "evaluation" / "summary.json"), label, color, marker, offset)
        for p, label, color, marker, offset in (
            (root, "Original histories", TEAL, "o", 0.17),
            (repeat, "Fresh histories", BLUE, "^", -0.17),
        )
    ]
    fig, (first, contacts, personal) = panels(
        "How does ancestry influence a first encounter?",
        (
            "Expressed minus silent gap",
            "Before a first contact",
            "After personal experience",
        ),
        width=18.7,
        height=6.4,
        left=0.093,
        space=0.48,
        bottom=0.22,
    )
    for i, (key, _) in enumerate(
        (
            ("stable-random", "Difference"),
            ("random", "Arbitrary labels"),
            ("stable", "Stable effects"),
        )
    ):
        for data, label, color, marker, offset in runs:
            paired_row(
                first,
                data,
                f"{key}.connections-marker.new.frail.gap",
                i + offset,
                color,
                scale=100,
                spread=0.105,
                marker=marker,
                label=label if i == 0 else None,
            )
    first.axvline(0, color=GRAY, lw=1)
    first.set(
        xticks=(-5, 0, 5, 10, 15, 20),
        xlim=(-6, 23),
        yticks=(0, 1, 2),
        yticklabels=("Difference", "Arbitrary labels", "Stable effects"),
        ylim=(-0.48, 2.48),
        xlabel="Per founding world (percentage points)",
    )
    conditions = (("zero", "Zero"), ("marker", "Silent"), ("connections", "Expressed"))
    for i, (key, _) in enumerate(conditions):
        for j, category in enumerate(("harmful", "safe")):
            for data, _, color, marker, offset in runs:
                paired_row(
                    contacts,
                    data,
                    f"stable.conditional.{key}.new.frail.{category}",
                    2 * i + j + offset,
                    color,
                    scale=100,
                    spread=0.11,
                    marker=marker,
                )
    contacts.set(
        yticks=range(6),
        yticklabels=[
            f"{name} · {label}"
            for _, name in conditions
            for label in ("harmful", "safe")
        ],
        xlim=(-2, 88),
        ylim=(-0.5, 5.5),
        xlabel="Contact in occupied worlds (%)",
    )
    for y in (1.5, 3.5):
        contacts.axhline(y, color=GRAY, lw=0.6, alpha=0.6)
    selected = (
        ("conflicts", "Contradicts"),
        ("new", "No contact"),
        ("agrees", "Agrees"),
    )
    for i, (key, _) in enumerate(selected):
        for data, _, color, marker, offset in runs:
            paired_row(
                personal,
                data,
                f"stable.conditional.connections.{key}.frail.gap",
                i + offset,
                color,
                scale=100,
                spread=0.11,
                marker=marker,
            )
    personal.axvline(0, color=GRAY, lw=1)
    personal.set(
        yticks=(0, 1, 2),
        yticklabels=[k for _, k in selected],
        xlim=(-90, 94),
        xticks=(-80, -40, 0, 40, 80),
        ylim=(-0.48, 2.48),
        xlabel="Safe − harmful contact (percentage points)",
    )
    finish(
        fig,
        root / "disposition.png",
        "Vulnerable bodies  ·  The gap compares contact with the two groups of ancestral materials. Center and right use occupied stable worlds. Each set shows the same seven trained brains, means and pointwise 95% intervals.",
        legend=first,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("results/disposition"))
    parser.add_argument(
        "--repeat", type=Path, default=Path("results/disposition-check")
    )
    plot(**vars(parser.parse_args()))
