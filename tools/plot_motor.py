"""Show acquisition, reversal and transfer of private action weights."""

import argparse
from pathlib import Path

import numpy as np

from alife.experiments.archive import load
from tools.figures import BLUE, GRAY, ORANGE, TEAL, dots, finish, panels


def plot(root):
    info = load(root / "summary.json")
    m = info["means"]
    window = info["design"]["window"]
    fig, (a, b, c) = panels(
        "Can an individual relearn how to move?",
        ("Same motor", "Motor reversed at tick 320", "Transfer to a fresh body"),
        width=15.6,
        height=5.55,
        bottom=0.275,
        space=0.315,
    )
    times = np.arange(8) * window + window / 2
    for ax, key in ((a, "stable"), (b, "reversed")):
        ax.axhline(0, ls="--", lw=0.85, color=GRAY)
        ax.axvline(4 * window, ls=":", lw=1, color=GRAY)
        for name, color, marker, label in (
            ("retained", TEAL, "o", "Full retention"),
            ("fading", ORANGE, "s", "1% decay"),
            ("uniform", GRAY, "^", "No updates"),
        ):
            record = m[name]["windows"]
            y = [1000 * w["net"] for w in record["initial"] + record[key]]
            ax.plot(times, y, color=color, marker=marker, label=label, lw=2, ms=4.8)
        ax.set(
            xticks=np.arange(5) * 2 * window,
            xlim=(0, 8 * window),
            ylim=(-29, 31),
            xlabel="Tick",
            ylabel="Net energy per tick × 1,000",
        )
    transfer = load(root / "settled" / "retained.json.gz")["settled"]
    for i, speed in enumerate(("0.13", "0.075")):
        for j, (t, color, marker) in enumerate(
            (("matched", TEAL, "o"), ("empty", GRAY, "^"), ("reversed", BLUE, "s"))
        ):
            x = i * 3 + j
            y = np.array(transfer[speed][t]["time"]).reshape(16, -1).mean(1)
            dots(c, x, y, color, marker, spread=0.22)
    c.set(
        xticks=range(6),
        xticklabels=["Same", "Empty", "Reversed"] * 2,
        xlim=(-0.55, 5.55),
        ylim=(45, 203),
        ylabel="Ticks alive out of 192",
    )
    c.grid(axis="x", visible=False)
    c.tick_params(axis="x", labelsize=8.8)
    c.axvline(2.5, color=GRAY, lw=0.8, alpha=0.6)
    for x, v in ((1, "Speed .130"), (4, "Speed .075")):
        c.text(x, -0.206, v, transform=c.get_xaxis_transform(), ha="center", color=GRAY)
    finish(
        fig,
        root / "learning.png",
        "Each curve averages 1,024 lives in 80-tick windows. Transfer uses frozen weights from tick 320, with corrected costs. Open points show block means over 64 new worlds.",
        legend=a,
        columns=3,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("results/motor"))
    plot(p.parse_args().root)
