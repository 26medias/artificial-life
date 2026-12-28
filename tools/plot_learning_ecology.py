"""Show selection, losses of whole populations and reciprocal competition."""

import argparse
from pathlib import Path

import numpy as np

from alife.experiments.archive import load
from tools.figures import BLUE, GRAY, ORANGE, TEAL, VIOLET, finish, panels


def plot(root):
    fig, (a, b, c) = panels(
        "Selection changed how much learners forgot",
        (
            "Inherited retention",
            "Populations still occupied",
            "Changing origin minus stable origin",
        ),
        width=15.3,
        height=5.35,
        bottom=0.265,
        space=0.32,
        left=0.065,
    )
    for stem, label, color in (
        ("fixed", "Stable", TEAL),
        ("every-256", "1 in 256", BLUE),
        ("every-128", "1 in 128", ORANGE),
        ("every-64", "1 in 64", VIOLET),
    ):
        data = load(root / "selection" / f"{stem}-low.json.gz")
        history = data["history"]
        last = data["last"]
        end = np.array(last["values"])[..., 0].sum(1) / np.array(last["alive"]).sum(1)
        times, retained, occupied = [], [], []
        for row in history:
            times.append(row["tick"])
            n = np.array(row["size"])
            prior = np.array(row["traits"])[:, 0] / n.clip(min=1)
            retained.append(np.where(n > 0, prior, end).mean())
            occupied.append((n > 0).mean() * 100)
        a.plot(times, np.array(retained) * 100, color=color, lw=2, label=label)
        b.plot(times, occupied, color=color, lw=2)
    for ax in (a, b):
        ax.set(xticks=[0, 1152, 2304, 3456, 4608], xlabel="Tick", xlim=(0, 4608))
    a.set(ylabel="Kept at each update (%)", ylim=(98.85, 100))
    b.set(ylabel="Worlds with living bodies (%)", ylim=(0, 105))
    report = load(root / "competition" / "summary.json")["competition"]["active"]
    c.axhline(0, color=GRAY, ls="--", lw=1)
    for i, (target, color) in enumerate((("stable", TEAL), ("changing", ORANGE))):
        for j, sample in enumerate(("all", "survivors")):
            x = i * 2 + j
            result = report[sample][target]
            lo, hi = np.array(result["percentiles"]) * 12
            y = result["mean"] * 12
            c.vlines(x, lo, hi, color=color, lw=2)
            c.scatter(
                x,
                y,
                s=68,
                facecolor=color if not j else "white",
                edgecolor=color,
                lw=2,
                zorder=3,
            )
            c.text(
                x,
                lo - 0.26,
                f"{y:+.2f}",
                ha="center",
                va="top",
                color=color,
                weight="bold",
            )
    c.set(
        xticks=range(4),
        xticklabels=["All", "Both live"] * 2,
        xlim=(-0.6, 3.6),
        ylim=(-5.4, 0.5),
        ylabel="Difference in living descendants",
    )
    c.grid(axis="x", visible=False)
    c.axvline(1.5, color=GRAY, lw=0.8, alpha=0.5)
    for x, t in ((0.5, "Stable test"), (2.5, "1 in 128 test")):
        c.text(x, -0.195, t, ha="center", color=GRAY, transform=c.get_xaxis_transform())
    finish(
        fig,
        root / "selection.png",
        "Each curve covers 256 worlds. Retention uses the last occupied mean after extinction. Competition shows all pairs or the 182 with both source populations alive. Bars give 95% bootstrap intervals.",
        legend=a,
        columns=4,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("results/learning-ecology"))
    plot(p.parse_args().root)
