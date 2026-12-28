"""Show the benefit of sensory transfer and the cost of transferring an old association."""

import argparse
from pathlib import Path

import numpy as np

from alife.experiments.archive import load
from tools.figures import BLUE, GRAY, ORANGE, TEAL, dots, finish, panels


def plot(root):
    data = load(root / "summary.json")
    rows = data["fits"][1:]
    paired = data["main"]["contrasts"]["estimates"]
    fig, (net, time, changes) = panels(
        "What happens when the lights go out?",
        (
            "Net return after the switch",
            "When does the old memory help?",
            "Change the body or the world",
        ),
        width=16.25,
        height=5.5,
        space=0.335,
        left=0.059,
        bottom=0.27,
    )

    for ax in (net, time):
        ax.axhline(0, lw=1.2, color=GRAY, ls=":")
        ax.grid(axis="x", visible=False)
    for i, case in enumerate(("dusk", "dawn", "reversal")):
        for arm, off, color, label, marker in (
            ("intact", -0.11, TEAL, "Shared keys", "o"),
            ("reflected", 0.11, BLUE, "Reflected odor keys", "s"),
        ):
            ys = [r[f"{case}.{arm}"]["net"][1] for r in rows]
            dots(net, i + off, ys, color, marker, label=label if i == 0 else None)
    net.set(
        xlim=(-0.48, 2.48),
        xticks=range(3),
        xticklabels=["Light to\nodor", "Odor to\nlight", "Light to odor\neffects flip"],
        ylabel="Gains − injuries − movement cost",
    )

    def contrast(k):
        v = paired[f"{k}.minus_reflected.net"]
        return np.array(v["mean"]), np.array(v["percentiles"]).T

    for k, color, marker, title in (
        ("dusk", TEAL, "o", "Stable effects"),
        ("reversal", ORANGE, "^", "Reversed effects"),
    ):
        mean, (lo, hi) = contrast(k)
        x = np.arange(4)
        time.plot(x, mean[6:], marker=marker, color=color, lw=2)
        time.fill_between(x, lo[6:], hi[6:], color=color, alpha=0.15, lw=0)
        time.annotate(
            title,
            (3, mean[9]),
            xytext=(0, 16 if k == "dusk" else -22),
            textcoords="offset points",
            ha="right",
            color=color,
            weight="bold",
        )
    time.set(
        xlim=(-0.2, 3.2),
        xticks=x,
        xticklabels=["48–59", "60–71", "72–83", "84–95"],
        xlabel="Ticks in darkness",
        ylabel="Net difference per 12 ticks",
    )
    time.margins(y=0.18)

    changes.axvline(0, lw=1.2, color=GRAY, ls=":")
    changes.grid(axis="y", visible=False)
    settings = (
        ("brief", "One release"),
        ("dusk", "Standard"),
        ("small", "Smaller body"),
        ("crowded", "Ten surfaces"),
        ("drift", "Drift only"),
    )
    for i, (k, _) in enumerate(settings):
        mean, bounds = contrast(k)
        y = mean[1]
        color = ORANGE if y < 0 else TEAL
        changes.hlines(i, *bounds[:, 1], lw=2, color=color)
        changes.scatter(y, i, color=color, s=41, zorder=3)
    changes.set(
        ylim=(len(settings) - 0.55, -0.55),
        yticks=np.arange(len(settings)),
        yticklabels=[label for _, label in settings],
        xlabel="Net difference over 48 dark ticks",
    )
    finish(
        fig,
        root / "nocturnal.png",
        "Each open circle is a fit tested in 2,048 lives. Differences compare shared keys with reflected odor keys. Bands and bars show 95% intervals over seven fits.",
        legend=net,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("results/nocturnal/evaluation"))
    plot(**vars(p.parse_args()))
