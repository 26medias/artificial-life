"""Plot behavioral value, predictive calibration and causal swaps in paired lives."""

import argparse
from pathlib import Path

from alife.experiments.archive import load
from tools.figures import BLUE, GRAY, ORANGE, TEAL, VIOLET, dots, finish, panels

MODES = ("latent", "grounded", "decoded", "immediate", "fixed")


def plot(source, out):
    data = load(source / "summary.json")
    fig, (a, b, c) = panels(
        "What do the internal signals predict?",
        (
            "A stream of new surfaces",
            "Reading the two concentrations",
            "Exchange both concentrations",
        ),
        width=15.6,
        height=5.55,
        bottom=0.258,
        space=0.315,
    )
    rows = data["records"]
    optimum = rows[0]["metrics"]["reference"]["optimum"]
    a.axhline(optimum, color=GRAY, ls="--", lw=0.9)
    for ax in (a, b):
        ax.grid(axis="x", visible=False)
    for j, mode in enumerate(MODES):
        fits = [r["metrics"] for r in rows if r["mode"] == mode]
        dots(a, j, [r["worlds"]["single"]["net"] for r in fits], TEAL, spread=0.13)
        for i, (name, color, marker) in enumerate(
            (("direct", BLUE, "o"), ("linear", ORANGE, "s"))
        ):
            dots(
                b,
                j + 0.25 * (i - 0.5),
                [r["forecast"][name] for r in fits],
                color,
                marker,
                spread=0.084,
            )
    for ax in (a, b):
        ax.set(
            xticks=range(5),
            xticklabels=["Latent", "Grounded", "Decoded", "Immediate", "Fixed"],
            xlim=(-0.5, 4.5),
        )
        ax.tick_params(axis="x", labelsize=8.8)
    a.set(ylabel="Net units per decision", ylim=(0, optimum * 1.18))
    b.set_ylabel("RMS error against posterior")
    b.set_ylim(bottom=0)
    b.text(
        0.02,
        0.96,
        "Direct",
        color=BLUE,
        weight="bold",
        transform=b.transAxes,
        va="top",
        fontsize=9,
    )
    b.text(
        0.02,
        0.89,
        "Fitted readout",
        color=ORANGE,
        weight="bold",
        transform=b.transAxes,
        va="top",
        fontsize=9,
    )
    c.axhline(0, color=GRAY, ls="--", lw=0.9)
    for kind, color in (("novel", TEAL), ("familiar", VIOLET)):
        series = data["summary"]["means"]["grounded"]["probes"][kind]
        for name, style, marker, label in (
            ("accept", "-", "o", "ordinary"),
            ("swap_both", "--", "s", "swapped"),
        ):
            v = series[name]["contrast"]
            c.plot(
                range(len(v)),
                v,
                color=color,
                ls=style,
                lw=1.8,
                marker=marker,
                ms=4.5,
                label=f"{kind.capitalize()}, {label}",
            )
    c.set(
        ylabel="Difference in opening probability",
        xlabel="Intervening refusals",
        xticks=range(len(data["delays"])),
        xticklabels=data["delays"],
        ylim=(-1.1, 1.1),
    )
    finish(
        fig,
        out / "signals.png",
        "Dashed benchmark at left uses the known environmental process. Right shows grounded policies after benefit versus injury. Only the last decision receives swapped values.",
        legend=c,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, default=Path("results/appraisal/evaluation"))
    p.add_argument("--out", type=Path, default=Path("results/appraisal"))
    a = p.parse_args()
    plot(a.source, a.out)
