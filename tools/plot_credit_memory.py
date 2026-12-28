"""Compare a single sensory substitution with actual use in further lives."""

import argparse
from pathlib import Path

import numpy as np

from alife.experiments.archive import load
from alife.experiments.credit_memory import LAGS
from tools.figures import BLUE, GRAY, ORANGE, TEAL, VIOLET, dots, finish, panels

SENSES = {
    "stock": "Stock",
    "scent": "Scent",
    "optics": "Surfaces",
    "motion": "Motion",
    "touch": "Touch",
    "reserve": "Energy",
    "prediction": "Prediction",
    "commands": "Actions",
}
LINES = (("leaky", TEAL, "o", "Leaky"), ("direct", BLUE, "s", "Direct"))


def plot(root):
    data = load(root / "summary.json")
    m = data["mechanism"]
    fig, (a, b, c) = panels(
        "How long can one sensory change influence learning?",
        ("Replace one reading", "Replace one full frame", "Replace the regulator"),
        height=5.5,
        width=15.2,
        bottom=0.26,
        left=0.082,
        space=0.36,
    )
    order = sorted(SENSES, key=lambda k: np.mean(m["leaky"]["channels"][k]))
    for j, (name, color, marker, label) in enumerate(LINES):
        rows = m[name]
        y = np.arange(len(order)) + 0.15 - 0.30 * j
        x = np.array([np.mean(rows["channels"][k]) for k in order]) * 100
        a.hlines(y, 0, x, lw=1.6, color=color, alpha=0.65)
        a.scatter(x, y, marker=marker, color=color, s=36, label=label)
        lag = np.array([rows["lag"][str(t)] for t in LAGS]) * 100
        b.plot(LAGS, lag, color=color, alpha=0.16, lw=0.8)
        b.plot(LAGS, lag.mean(1), color=color, marker=marker, lw=2.1, ms=5)
    a.set(
        yticks=range(len(order)),
        yticklabels=[SENSES[k] for k in order],
        xlabel="Change in proposal (percentage points)",
        xlim=(0, None),
    )
    b.axvline(3, color=GRAY, lw=1.1, ls=":")
    b.annotate(
        "Frame leaves history",
        xy=(3, 6.0),
        xytext=(5, 6.0),
        arrowprops={"arrowstyle": "-", "color": GRAY},
        color=GRAY,
        fontsize=9.4,
        va="center",
    )
    b.set(
        xticks=[0, 3, 5, 8, 12, 16],
        xlim=(-0.5, 16.5),
        ylim=(-0.4, None),
        xlabel="Decisions since replacement",
        ylabel="Change (percentage points)",
    )
    c.axhline(0, color=GRAY, lw=1)
    for i, key in enumerate(("direct", "touch", "active", "table", "majority")):
        for j, (scene, color, marker, caption) in enumerate(
            (
                ("home", VIOLET, "D", "Original body"),
                ("inertia", ORANGE, "^", "Inertial body"),
            )
        ):
            dif = data["trials"][scene]["early"]["replacement"][key]["differences"]
            dots(
                c,
                i - 0.135 + j * 0.27,
                np.array(dif) * 1000,
                color,
                marker,
                label=caption if not i else None,
            )
    c.set(
        xticks=range(5),
        xticklabels=["Direct", "Touch", "Touch\n+ use", "Table", "Majority"],
        ylabel="Net change per tick × 1,000",
        xlim=(-0.54, 4.54),
    )
    c.tick_params(axis="x", labelsize=9.3)
    c.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.17),
        ncol=2,
        frameon=False,
        fontsize=9.6,
    )
    finish(
        fig,
        root / "memory.png",
        "Left and center show absolute changes in the probability of reinforcing the pump. Right shows the first 128 free decisions relative to leaky regulation. Thin lines and open dots show each fit.",
        legend=a,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("results/credit-memory"))
    plot(p.parse_args().root)
