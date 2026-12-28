"""Contrast time gained by one family and its share of a changing community."""

import argparse
from pathlib import Path

import numpy as np

from alife.experiments.archive import load
from alife.experiments.companions import TYPES
from tools.figures import GRAY, ORANGE, TEAL, VIOLET, finish, panels


def plot(root):
    summary = load(root / "summary.json")
    est = summary["intervals"]["estimates"]
    fig, (time, share, effect) = panels(
        "How much does it help a family to see its neighbors?",
        (
            "Time lived by one family",
            "Share of all time lived",
            "Does it matter who can see?",
        ),
        width=16.4,
        height=5.7,
        left=0.063,
        space=0.33,
        bottom=0.26,
    )
    colors = [TEAL, ORANGE, VIOLET]
    x = np.arange(len(TYPES))
    for axis, key, scale, upper, ylabel in (
        (time, "tag_body_ticks", 1, 650, "Family decisions"),
        (share, "share", 100, 11.7, "Family share (%)"),
    ):
        for i, (focal, color) in enumerate(zip(TYPES, colors, strict=True)):
            y = scale * np.array([est[f"{focal}.{b}.{key}"]["mean"][-1] for b in TYPES])
            axis.bar(
                x + 0.26 * (i - 1), y, width=0.238, label=focal.title(), color=color
            )
        axis.grid(axis="x", visible=False)
        axis.set(
            xticks=x,
            xticklabels=[k.title() for k in TYPES],
            ylim=(0, upper),
            ylabel=ylabel,
            xlabel="Other 13 founding families",
        )
        axis.legend(
            loc="upper center",
            ncol=3,
            frameon=False,
            fontsize=9.25,
            columnspacing=1.15,
            handlelength=1.3,
        )
    share.axhline(100 / 14, color=GRAY, lw=1.5, ls=":")
    effect.axhline(0, color=GRAY, lw=1.15, ls=":")
    ticks = summary["ticks"]
    for name, color, marker in (("masked", ORANGE, "s"), ("adapted", VIOLET, "o")):
        row = est[f"vs_{name}.interaction.tag_body_ticks"]
        lo, hi = np.asarray(row["percentiles"]).T
        effect.fill_between(ticks, lo, hi, color=color, alpha=0.12, linewidth=0)
        effect.plot(
            ticks,
            row["mean"],
            label="Ordinary vs " + name,
            lw=2.15,
            color=color,
            marker=marker,
            ms=5,
        )
    effect.legend(loc="upper left", frameon=False, fontsize=9.3)
    effect.set(xticks=ticks, xlabel="Elapsed steps", ylabel="Extra family decisions")
    finish(
        fig,
        root / "companions.png",
        "Bar colors identify the focal family. The dotted line marks one fourteenth. Right panel shows how much more the ordinary family gains when its peers also see. Bands resample seven searches.",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("results/companions"))
    plot(**vars(parser.parse_args()))
