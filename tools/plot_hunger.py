"""Survival, sensory ablations and the response to a remembered injury."""

import argparse
from pathlib import Path

import numpy as np

from alife.experiments.archive import load
from tools.figures import BLUE, GRAY, ORANGE, TEAL, VIOLET, dots, finish, panels

MODES = (
    ("unfelt", "Unfelt", GRAY),
    ("latent", "Latent", BLUE),
    ("grounded", "Grounded", VIOLET),
    ("immediate", "Immediate", TEAL),
)


def plot(root):
    summary = load(root / "evaluation" / "summary.json")
    estimates, fits = summary["estimates"], summary["fits"]
    fig, (survival, drops, risk) = panels(
        "Learning when to risk a wound",
        (
            "Two needs, two inlets",
            "What costs time alive?",
            "Risk a familiar injury?",
        ),
        width=16.4,
        height=5.8,
        left=0.053,
        bottom=0.27,
        space=0.35,
    )
    t = np.arange(1, 49)
    for i, (mode, label, color) in enumerate(MODES):
        line = estimates[mode + ".ordinary.survival"]
        survival.plot(t, 100 * np.array(line["mean"]), lw=2.1, color=color, label=label)
        survival.fill_between(
            t, *(100 * np.array(line["percentiles"]).T), color=color, alpha=0.10
        )
        for j, (arm, ink, key) in enumerate(
            (
                ("fixed", ORANGE, "Fix reserve readings"),
                ("no_recall", BLUE, "Block recall"),
                ("donor", TEAL, "Swap readings"),
            )
        ):
            item = estimates[f"{mode}.ordinary-{arm}.lifetime"]
            x = i + (j - 1) * 0.23
            drops.bar(
                x,
                item["mean"][0],
                lw=0,
                width=0.215,
                color=ink,
                zorder=3,
                label=key if not i else None,
            )
            drops.vlines(
                x, *item["percentiles"][0], colors="#17252b", lw=1.45, zorder=4
            )
        delta = np.array(fits[mode + ".harmful.familiar.conflict"])[:, 0]
        dots(risk, i, 100 * delta, color, spread=0.19)
    survival.set(
        ylim=(0, 102),
        xlim=(1, 48),
        xticks=(1, 12, 24, 36, 48),
        xlabel="Decision",
        ylabel="Still alive (%)",
    )
    labels = [x[1] for x in MODES]
    for ax in drops, risk:
        ax.axhline(0, color=GRAY, ls=":", lw=1.15)
        ax.grid(axis="x", visible=False)
        ax.set(xticks=range(4), xticklabels=labels, xlim=(-0.55, 3.55))
        ax.tick_params(axis="x", labelsize=9.3)
    drops.set(ylabel="Steps lost per starting body")
    drops.legend(loc="upper left", frameon=False, fontsize=9.4)
    drops.set_ylim(top=1.12 * drops.get_ylim()[1])
    risk.set(
        ylabel="Hungry minus frail (percentage points)",
        xlabel="Change only the last readings",
    )
    finish(
        fig,
        root / "hunger.png",
        "Bands and bars show pointwise 95% intervals across training fits. At right, open circles show the fits and filled dots their means. The body can wait or take one harmful meal.",
        legend=survival,
        columns=4,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("results/hunger"))
    plot(parser.parse_args().root)
