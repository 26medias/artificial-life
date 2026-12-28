"""How specific components of inherited reinforcement change a competition."""

import argparse
from pathlib import Path

from alife.experiments.archive import load
from tools.figures import BLUE, GRAY, ORANGE, TEAL, finish, paired_row, panels


def plot(root):
    data = load(root / "summary.json")
    fig, (all_terms, credit, learn) = panels(
        "Which inherited weights help a family compete?",
        (
            "Anchored, immediate regulation",
            "Remove the outflow weight",
            "Remove the private update",
        ),
        width=17.2,
        height=5.8,
        space=0.52,
        bottom=0.24,
        left=0.115,
    )
    items = (
        ("Identical", "same"),
        ("No outflow", "no_export"),
        ("No integrity", "no_integrity"),
        ("Matched payment", "matched"),
        ("No energy", "no_fuel"),
        ("No update", "no_update"),
    )
    for axis in (all_terms, credit, learn):
        axis.axvline(0, color=GRAY, ls="--", lw=1)
        axis.set_xlabel("Original minus rival (living bodies)")
    all_terms.set_yticks(range(len(items)), [s for s, _ in reversed(items)])
    all_terms.set_ylim(-0.5, 5.5)
    for j, (_, term) in enumerate(reversed(items)):
        color = {"no_export": ORANGE, "no_update": TEAL}.get(term, BLUE)
        paired_row(all_terms, data, "immediate.anchor." + term + ".advantage", j, color)
    for axis, field, color in (
        (credit, "no_export", ORANGE),
        (learn, "no_update", TEAL),
    ):
        axis.axhline(1.5, color=GRAY, lw=0.8)
        axis.set_yticks(range(4), ["Latent", "Immediate"] * 2)
        axis.set_ylim(-0.5, 3.5)
        for y, body in ((2, "anchor"), (0, "stride")):
            axis.text(
                -0.32,
                y + 0.5,
                "Anchored" if body == "anchor" else "Moving",
                transform=axis.get_yaxis_transform(),
                rotation=90,
                weight="bold",
                va="center",
                ha="center",
                size=10,
            )
            for offset, mode in enumerate(("latent", "immediate")):
                paired_row(
                    axis, data, f"{mode}.{body}.{field}.advantage", y + offset, color
                )
    finish(
        fig,
        root / "lineage-test.png",
        f"At step 512, each family competes against its own variant. Reverse the starting positions and average both outcomes. Open circles show {data['units']} fitted pairs. Lines show paired 95% intervals.",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("results/lineage-test"))
    plot(parser.parse_args().root)
