"""Plot the matched comparison and identify paired wins that survived erasure."""

import argparse
from pathlib import Path

import numpy as np

from alife.experiments import return_trips as tr
from alife.experiments.archive import load
from tools import figures as f
from tools.return_trips_report import summarize


def plot(root=tr.ROOT):
    result, pairs, _ = summarize(load(root / "trials.json.gz"))
    follow = sorted(
        [p for p in pairs if not p["development"]], key=lambda p: p["steady_recovery"]
    )
    fig, (a, b) = f.panels(
        "A good habit can be hard to break",
        (
            "What happens when the short path changes?",
            "Which training worked better on trips 6–8?",
        ),
        width=14.1,
        height=5.9,
        left=0.079,
        right=0.972,
        space=0.25,
        bottom=0.224,
    )
    main = (
        (f.TEAL, "changing", "With changes", "o"),
        (f.ORANGE, "steady", "Steady ground", "s"),
    )
    x = np.arange(1, 13)
    a.axvspan(5.5, 8.5, color="#e3f0e5")
    a.axvline(4.5, c=f.MUTED, lw=1.4, ls="--")
    for color, name, label, marker in main:
        values = (
            100
            * np.array(result["timelines"][name]["once"])
            / (result["pairs"] * result["starts"])
        )
        a.plot(x, values, marker=marker, c=color, lw=2.4, ms=6, label=label, zorder=3)
    a.set_xlim(0.65, 12.35)
    a.text(4.35, 94, "Swap", ha="right", va="center", color=f.MUTED, weight="bold")
    a.text(7, 94, "Test", ha="center", va="center", color=f.TEAL, weight="bold")
    a.set_xticks(x)
    a.set_xlabel("Trip number")
    a.set_ylabel("Meals reached (%)")
    for ax in (a, b):
        ax.set_ylim(-4, 103)
        ax.set_yticks(range(0, 101, 20))
        ax.grid(axis="x", visible=False)
    xs = np.arange(len(follow))
    b.vlines(
        xs,
        [p["changing_recovery"] for p in follow],
        [p["steady_recovery"] for p in follow],
        color="#aababd",
        lw=2.3,
        zorder=2,
    )
    for color, name, _, marker in main:
        b.scatter(
            xs,
            [p[name + "_recovery"] for p in follow],
            color=color,
            marker=marker,
            s=46,
            edgecolor="white",
            lw=0.6,
            zorder=3,
        )
    fixed = [i for i, p in enumerate(follow) if p["changing_erasure_changes"] == 0]
    b.scatter(
        fixed,
        [follow[i]["changing_recovery"] for i in fixed],
        facecolor="none",
        edgecolor=f.INK,
        s=126,
        lw=1.25,
        zorder=4,
    )
    b.set_xlim(-0.9, len(xs) - 0.1)
    b.set_xticks(xs, [p["seed"] % 100 for p in follow], fontsize=8.9)
    b.set_xlabel("Training pair, sorted by the steady brain’s score")
    b.set_ylabel("Meals reached (%)")
    f.finish(
        fig,
        root / "return-trips.png",
        "Left   Each point averages 24 brains over 512 starts each.      Right   A ring marks a brain whose meals and misses stayed identical when we erased memory.",
        legend=a,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=tr.ROOT)
    plot(p.parse_args().root)
