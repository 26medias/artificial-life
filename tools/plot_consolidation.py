"""Show the learned time course, the effect of mistiming and the fixed frontier."""

import argparse
from pathlib import Path

import numpy as np

from alife.experiments.archive import load
from tools.figures import BLUE, GRAY, ORANGE, TEAL, VIOLET, finish, panels

KINDS = (("leaky", TEAL, "o"), ("direct", BLUE, "s"), ("fitted", VIOLET, "^"))


def plot(root):
    report = load(root / "summary.json")
    groups = report["groups"]
    fixed = report["fixed"]
    runs = [
        load(root / f"leaky-{r['seed']}.json.gz")["values"]
        for r in groups["leaky"]["records"]
    ]

    def series(name, key):
        return np.array([r[name][key] for r in runs])

    fig, (a, b, c) = panels(
        "When an old motor strategy becomes harmful",
        (
            "How much is retained?",
            "Recovery depends on timing",
            "Every fitted controller",
        ),
        width=15.8,
        height=5.5,
        bottom=0.24,
        left=0.061,
        space=0.33,
    )
    for ax in (a, b):
        ax.axvline(320, ls=":", color=GRAY, lw=1.5)
        ax.set_xlabel("Decision")
    for name, color, label in (
        ("turned", TEAL, "Reversed"),
        ("stable", GRAY, "Stable"),
    ):
        rates = series(name, "retention") * 100
        a.plot(rates.T, color=color, alpha=0.16, lw=0.95)
        a.plot(rates.mean(0), color=color, lw=2.25, label=label)
    a.set(
        ylabel="Weight retained (%)",
        xlim=(300, 409),
        xticks=[300, 320, 340, 360, 380, 400],
    )
    a.legend(loc="lower right", frameon=False)
    b.axhline(0, lw=1, color=GRAY)
    for name, color, label, t, position in (
        ("turned", TEAL, "Own schedule", 373, (373, 25)),
        ("delay", ORANGE, "80 ticks later", 486, (504, 4)),
        ("wrong_turned", GRAY, "Stable twin", 505, (505, -27)),
    ):
        x = series(name, "net").mean(0)
        avg = np.convolve(x, np.ones(8) / 8, mode="valid")
        b.plot(np.arange(7, len(x)), avg * 1000, color=color, lw=2)
        b.annotate(
            label,
            xy=(t, avg[t - 7] * 1000),
            xytext=position,
            ha="center",
            color=color,
            fontsize=9,
            arrowprops={"arrowstyle": "-", "color": color, "lw": 0.8},
        )
    b.set(
        xlim=(288, 552),
        xticks=[320, 380, 440, 500],
        ylabel="Net per tick × 1,000",
        ylim=(-30, 32),
    )
    rates = sorted(fixed, key=float)
    x, y = (
        np.array(
            [[fixed[k][case]["after"] for k in rates] for case in ("stable", "turned")]
        )
        * 1000
    )
    c.axhline(0, color=GRAY, lw=1)
    c.plot(x, y, ".-", color=GRAY, ms=8, lw=1.3, label="Fixed")
    for key, off in (("0.99", (-15, 10)), ("1.0", (-24, -1))):
        i = rates.index(key)
        c.annotate(
            key, (x[i], y[i]), xytext=off, textcoords="offset points", color=GRAY
        )
    for kind, color, marker in KINDS:
        points = (
            np.array(
                [
                    [r[k]["after"] for k in ("stable", "turned")]
                    for r in groups[kind]["records"]
                ]
            )
            * 1000
        )
        c.scatter(
            *points.T,
            s=39,
            marker=marker,
            linewidths=1.35,
            facecolors="none",
            edgecolors=color,
            label=kind.capitalize(),
        )
    c.set(
        xlim=(0, 29),
        ylim=(-27, 23),
        xlabel="Stable net × 1,000",
        ylabel="Reversed net × 1,000",
    )
    finish(
        fig,
        root.parent / "regulation.png",
        "The motor reverses at decision 320. The first two plots average leaky controllers. Thin curves show each fit. Net uses the last eight ticks in the middle and all 320 ticks after the change at right.",
        legend=c,
        columns=4,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--root", type=Path, default=Path("results/consolidation/evaluation")
    )
    plot(p.parse_args().root)
