"""Compare native and transplanted recognition in three types of host."""

import argparse
from pathlib import Path

from alife.experiments.archive import load
from tools.figures import BLUE, GRAY, ORANGE, TEAL, dots, finish, panels

ENCODERS = (
    ("fixed", ORANGE, "o", "Fixed"),
    ("grounded", TEAL, "s", "Grounded"),
    ("latent", BLUE, "D", "Latent"),
)


def plot(root):
    packet = load(root / "summary.json")
    fits = [
        v["values"]
        for v in packet["records"]
        if v["seed"] in packet["summary"]["seeds"]
    ]
    fig, (a, b, c) = panels(
        "When a new mark feels familiar",
        (
            "After a single contact",
            "Net benefit of opening",
            "Transfer to a walking body",
        ),
        width=14.6,
        height=5.25,
        bottom=0.26,
        space=0.32,
    )
    for ax in (a, b, c):
        ax.grid(axis="x", visible=False)
    b.axhline(0, ls="--", lw=0.9, color=GRAY)
    for i, (key, color, marker, label) in enumerate(ENCODERS):
        homes = [v["fixed"][key] for v in fits]
        for j, (test, metric) in enumerate(
            (("fresh", "merge"), ("fresh", "preference"), ("repeat", "preference"))
        ):
            values = [r["probe"][test][metric] for r in homes]
            dots(
                a,
                j + (i - 1) * 0.235,
                values,
                color,
                marker,
                spread=0.062,
                label=label + " keys" if j == 0 else None,
            )
        for j, condition in enumerate(("fresh", "independent", "usual", "permanent")):
            dots(
                b,
                j + (i - 1) * 0.23,
                [r["stream"][condition]["net"] for r in homes],
                color,
                marker,
                spread=0.065,
            )
        for j, (host, *_) in enumerate(ENCODERS):
            dots(
                c,
                j + (i - 1) * 0.235,
                [v[host][key]["walker"]["time"] for v in fits],
                color,
                marker,
                spread=0.065,
            )
    a.set(
        ylim=(-0.05, 1.05),
        ylabel="Fraction or probability difference",
        xticks=[0, 1, 2],
        xticklabels=[
            "New mark\nwould merge",
            "New mark\nresponse",
            "Same mark\nresponse",
        ],
        xlim=(-0.5, 2.5),
    )
    b.set(
        ylim=(-0.04, 0.65),
        ylabel="Net units per decision",
        xticks=range(4),
        xticklabels=["Fresh", "Random\nrisk", "Usual", "Lasting"],
        xlim=(-0.5, 3.5),
    )
    c.set(
        ylim=(0, 99),
        ylabel="Ticks alive out of 96",
        xticks=[0, 1, 2],
        xticklabels=["Fixed", "Grounded", "Latent"],
        xlim=(-0.5, 2.5),
        xlabel="Host controller",
    )
    finish(
        fig,
        root / "transplant.png",
        "Left and center use the fixed host. Response is the opening probability after benefit minus that after injury. Each color identifies the encoder used only for memory.",
        legend=a,
        columns=3,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("results/addressing"))
    plot(p.parse_args().root)
