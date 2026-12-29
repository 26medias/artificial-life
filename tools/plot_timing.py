"""Show a typical change across brains next to the large demo example."""

import argparse
import json
from pathlib import Path

from matplotlib.ticker import MultipleLocator, PercentFormatter

from tools.figures import GRAY, INK, MUTED, ORANGE, TEAL, finish, panels
from tools.timing_report import NETS, OUT


def plot(root=OUT):
    data = json.loads((root / "summary.json").read_text())
    fig, (rates, effects) = panels(
        "When does a swimmer need its warning?",
        (
            "Share that escaped across seven brains",
            "Earlier interruption minus later interruption",
        ),
        width=14.6,
        height=6.7,
        left=0.165,
        right=0.966,
        bottom=0.21,
        space=0.48,
    )
    for ax in (rates, effects):
        ax.grid(False, axis="y")
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", labelsize=11, pad=9)
        ax.set_xlim(0, 103)
        ax.xaxis.set_major_locator(MultipleLocator(25))
        ax.invert_yaxis()
    rates.xaxis.set_major_formatter(PercentFormatter(decimals=0))
    modes = [
        ("full", "Always available", GRAY),
        ("rush", "Hidden while aiming", TEAL),
        ("gap", "Hidden as charge starts", ORANGE),
        ("aim", "Only while aiming", GRAY),
        ("first", "Only on first move", GRAY),
        ("never", "Never available", GRAY),
    ]
    rates.set_yticks(range(len(modes)), [m[1] for m in modes])
    rates.set_ylim(5.6, -0.68)
    for y, (name, _, color) in enumerate(modes):
        v = data["meanEscapePercent"][name]
        rates.barh(y, v, color=color, height=0.54)
        rates.text(
            v + 2.5,
            y,
            f"{v:.1f}%",
            color=INK,
            ha="left",
            va="center",
            weight="bold",
            size=11,
        )
    rates.set_xlabel("Mean escape rate")
    ids = [*NETS[1:], NETS[0]]
    positions = [*range(7), 7.74]
    effects.set_yticks(positions, [*map(str, ids[:-1]), "Pip · 197011"])
    effects.set_ylim(8.45, -0.81)
    effects.axhline(6.87, color="#b8c7bd", lw=0.9)
    for y, net in zip(positions, ids, strict=True):
        value = data["networks"][str(net)]["rushVsGap"]["points"]
        if value is None:
            effects.text(2, y, "No eligible world", color=MUTED, va="center")
            continue
        color = TEAL if net != NETS[0] else "#805d89"
        effects.plot([0, value], [y, y], lw=2.5, color=color, solid_capstyle="round")
        effects.scatter(value, y, color=color, s=62, clip_on=False, zorder=3)
        effects.text(
            value + 2,
            y,
            f"{value:+.1f}" if value else "0",
            color=color,
            fontsize=10.5,
            weight="bold",
            va="center",
        )
    effects.set_xlabel("Difference in escape rate (percentage points)")
    fig.text(
        0.022,
        0.817,
        "The two highlighted bars hide the warning for one second, either while the biter aims or as the charge starts.",
        fontsize=12,
        color=MUTED,
    )
    finish(
        fig,
        root / "timing.png",
        "Each row on the right is one trained brain. A positive difference means more escapes when the warning was hidden earlier. Pip is excluded from the mean.",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=OUT)
    plot(p.parse_args().root)
