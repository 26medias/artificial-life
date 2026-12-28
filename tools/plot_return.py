"""Show how replacing an outgoing deposit changes the source through a live neighbor."""

import argparse
from pathlib import Path

import numpy as np

from alife.experiments.archive import load
from tools.figures import BLUE, GRAY, ORANGE, TEAL, VIOLET, finish, panels

GROUPS = (
    ("return", "siblings", TEAL, "o", "Two-way, siblings"),
    ("return", "mixed", BLUE, "s", "Two-way, mixed"),
    ("outward", "siblings", ORANGE, "D", "One-way, siblings"),
    ("outward", "mixed", VIOLET, "^", "One-way, mixed"),
)


def plot(root):
    summary = load(root / "fresh" / "summary.json")["summary"]
    fig, (a, b, c) = panels(
        "A partner can affect the sender's next choice",
        (
            "Which releases matter?",
            "Effect of swapping all releases",
            "Value of keeping the actuator",
        ),
        width=15.4,
        height=5.55,
        bottom=0.235,
        space=0.34,
    )
    for ax in (a, b, c):
        ax.axhline(0, ls="--", color=GRAY, lw=0.9)
    for i, (path, group, color, marker, label) in enumerate(GROUPS):
        r = summary[path][group]
        m = r["means"]
        drop = [m["intact"][0] - m[f"exchange_{t}"][0] for t in range(7)]
        a.plot(range(7), drop, label=label, marker=marker, color=color, lw=1.9, ms=5)
        for ax, key in ((b, "effect"), (c, "energy")):
            values = np.sort(r[key]["differences"])
            x = i // 2 + (0.16 if i % 2 else -0.16)
            offset = ((np.arange(len(values)) * 0.61803398875) % 1 - 0.5) * 0.215
            ax.scatter(x + offset, values, s=13, c=color, alpha=0.35, edgecolors="none")
            ax.plot([x - 0.125, x + 0.125], [values.mean()] * 2, color=color, lw=2.8)
            ax.scatter(
                x,
                values.mean(),
                color=color,
                s=62,
                edgecolors="white",
                lw=1,
                marker=marker,
                zorder=3,
            )
    a.set(
        xlabel="Tick of single outgoing swap",
        xticks=range(7),
        ylabel="Drop in sender success",
        ylim=(-0.03, 0.42),
    )
    for ax in (b, c):
        ax.set(
            xticks=[0, 1],
            xticklabels=["Two-way", "One-way"],
            xlabel="Transmission during evolution",
            xlim=(-0.52, 1.52),
        )
    b.set_ylabel("Drop in sender success")
    c.set_ylabel("Personal energy advantage")
    finish(
        fig,
        root / "response.png",
        "All tests allow two-way transmission. Points in the two right panels show the 64 independently evolved populations per condition. Large symbols show the means.",
        legend=a,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("results/return-path"))
    plot(p.parse_args().root)
