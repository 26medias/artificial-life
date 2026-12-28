"""Selection, persistence and costs in finite populations with and without pumps."""

import argparse
from pathlib import Path

from matplotlib.lines import Line2D

from alife.experiments.archive import load
from alife.experiments.pump_access import PRICES
from tools.figures import GRAY, ORANGE, TEAL, finish, panels


def plot(root):
    s = load(root / "summary.json")
    fig, (a, b, c) = panels(
        "When is a pump worth inheriting?",
        (
            "Four of eight founders",
            "One rare founder",
            "Everyone has the same equipment",
        ),
        width=15.9,
        height=5.6,
        bottom=0.245,
        left=0.059,
        space=0.345,
    )
    for basal, color in ((0.013, TEAL), (0.016, ORANGE)):
        keys = [f"{basal:g}-{price:g}" for price in PRICES]
        for rule, style in (("joint", "-"), ("uniform", "--")):
            estimates = [s["effects"][k + "-" + rule] for k in keys]
            x = [v * 1000 for v in PRICES]
            y = [e["mean"] for e in estimates]
            a.plot(
                x,
                y,
                ls=style,
                marker="o",
                ms=5,
                c=color,
                lw=2,
                label=f"{basal:g} maintenance" if rule == "joint" else None,
            )
            for point, e in zip(x, estimates, strict=True):
                a.vlines(point, *e["percentiles"], lw=1.7, color=color)
        for label, style in (("rare", "-"), ("common", "--")):
            counts = [s["conditions"][k + "-joint-" + label] for k in keys]
            y = [v["carriers" if label == "rare" else "noncarriers"] for v in counts]
            b.plot(x, y, ls=style, c=color, marker="o", ms=5, lw=2)
        for label, style in (("all", "-"), ("none", "--")):
            y = [s["conditions"][k + "-joint-" + label]["count"] for k in keys]
            c.plot(x, y, ls=style, c=color, marker="o", ms=5, lw=2)
    for ax in (a, b, c):
        ax.set(xlabel="Pump command cost × 1,000", xticks=x, xlim=(1.7, 6.3))
    for ax, full, control in (
        (a, "Learns both actions", "Uniform pump draws"),
        (b, "Rare with a pump", "Rare without a pump"),
        (c, "All have pumps", "None have pumps"),
    ):
        ax.legend(
            handles=[
                Line2D([], [], lw=2, color=GRAY, ls=style, label=name)
                for style, name in (("-", full), ("--", control))
            ],
            frameon=False,
            loc="lower left" if ax is c else "upper right",
            fontsize=9,
        )
    a.axhline(0, ls=":", c=GRAY, lw=1)
    a.set(ylabel="Carriers minus noncarriers", ylim=(-8.05, 4.1))
    b.set(ylabel="Living descendants of the rare founder", ylim=(0, 2.3))
    c.set(ylabel="Living bodies per population", ylim=(0, 8))
    finish(
        fig,
        root / "cost.png",
        "All counts include extinct populations at tick 2,048. Left averages reciprocal placements in 256 worlds with paired 95% intervals. Middle and right use 256 worlds per condition.",
        legend=a,
        columns=2,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("results/pump-access"))
    plot(p.parse_args().root)
