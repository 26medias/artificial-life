"""Show the size of each independent replication and separate movement from hunger."""

import argparse
import csv
import json
from pathlib import Path

from matplotlib.ticker import PercentFormatter

from tools.angles_report import OUT
from tools.figures import BLUE, GRAY, INK, MUTED, ORANGE, TEAL, finish, panels

LABELS = {
    "quarter": ("Fast", TEAL),
    "eighth": ("Slow", ORANGE),
    "drift": ("Drifting food", BLUE),
    "neutral": ("Equal chance", GRAY),
}


def plot(root=OUT):
    data = json.loads((root / "summary.json").read_text())
    with (root / "history.csv").open() as file:
        values = {
            (int(row["network"]), row["setting"]): float(row["180"])
            for row in csv.DictReader(file)
            if int(row["generation"]) == data["generations"]
        }
    fig, (a, b) = panels(
        "How many descendants have opposite arms?",
        ("Share of each generation with straight bodies", "Final share for each brain"),
        width=13.45,
        height=5.94,
        left=0.062,
        right=0.96,
        space=0.26,
        bottom=0.225,
    )
    for k, (name, color) in LABELS.items():
        y = [row[3] for row in data["frequencies"][k]]
        a.plot(
            range(len(y)),
            y,
            color=color,
            lw=2.75 if k != "neutral" else 1.8,
            linestyle="--" if k == "neutral" else "-",
            label=name,
        )
        a.scatter([24], [y[-1]], color=color, s=38, zorder=4)
        a.text(
            24.8,
            y[-1],
            f"{100 * y[-1]:.1f}%",
            color=color,
            weight="bold",
            fontsize=10.7,
            va="center",
        )
    a.set(
        xlim=(0, 29.6),
        xticks=[0, 4, 8, 12, 16, 20, 24],
        ylim=(0, 0.46),
        xlabel="Generation",
    )
    a.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    a.set_yticks([0, 0.1, 0.2, 0.3, 0.4])
    b.axvline(values[0, "neutral"], color=GRAY, ls="--", lw=1.8)
    b.grid(visible=False, axis="y")
    for j, n in enumerate(data["networks"]):
        lo, hi = values[n, "eighth"], values[n, "quarter"]
        b.hlines(j, lo, hi, color="#b4c5c3", lw=3)
        for p, k, direction in [(lo, "eighth", -1), (hi, "quarter", 1)]:
            color = LABELS[k][1]
            b.scatter(p, j, color=color, s=55, zorder=5)
            b.text(
                p + 0.022 * direction,
                j,
                f"{100 * p:.1f}%",
                color=color,
                ha="left" if direction > 0 else "right",
                va="center",
                fontsize=10,
            )
    b.set_xlim(-0.11, 0.93)
    b.set_ylim(len(data["networks"]) - 0.43, -0.57)
    b.set_xticks([0, 0.2, 0.4, 0.6, 0.8])
    b.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    b.set_yticks(
        range(len(data["networks"])), [str(n) for n in data["networks"]], color=MUTED
    )
    b.set_xlabel("Share at generation 24")
    finish(
        fig,
        root / "inheritance.png",
        "Each row pairs fast and slow regrowth for one trained brain across 16 groups. The dashed line follows the same 16 groups when all parents are equally likely.",
        legend=a,
        columns=2,
    )
    fig, (a, b) = panels(
        "Why does a return trip become costly?",
        ("Meals on the same patch as two meals earlier", "Mean steps lived out of 48"),
        width=13.6,
        height=5.96,
        left=0.10,
        right=0.957,
        bottom=0.23,
        space=0.232,
    )
    marks = ["45°", "90°", "135°", "180°"]
    for j, k in enumerate(("quarter", "eighth", "drift")):
        name, color = LABELS[k]
        rows = data["fresh"][k]
        for ax, key, offset, top in [
            (a, "fraction", 0.022, 1),
            (b, "decisions", 1, 48),
        ]:
            y = [i + (j - 1) * 0.23 for i in range(4)]
            entries = [row[key] for row in rows]
            ax.barh(y, entries, height=0.182, color=color, label=name)
            for i, v in zip(y, entries, strict=True):
                ax.text(
                    v + offset,
                    i,
                    f"{v:.1%}" if ax is a else f"{v:.1f}",
                    fontsize=10.2,
                    va="center",
                    color=color,
                    weight="bold",
                )
            ax.set_xlim(0, top)
            ax.grid(visible=False, axis="y")
            ax.set_yticks(range(4), marks, weight="bold", fontsize=11, color=INK)
            ax.set_ylim(3.53, -0.53)
    a.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    a.set_xlabel("Fraction of meals from the third onward")
    b.set_xlabel("Decisions begun alive")
    b.set_xticks([0, 8, 16, 24, 32, 40, 48])
    finish(
        fig,
        root / "returns.png",
        "Each shape visits the same 2,048 new shores per brain. Drifting food grows back slowly and moves one patch per step. The surfaces stay put.",
        legend=a,
        columns=3,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=OUT)
    plot(parser.parse_args().root)
