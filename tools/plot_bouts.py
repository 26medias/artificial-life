"""Paired preference trajectories and lifetime intake after a reversal."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from alife.experiments.archive import load
from tools.figures import GRAY, ORANGE, TEAL, VIOLET, dots, finish, panels


def plot(root):
    data = load(root / "summary.json")
    fits = [data["fits"][str(s)] for s in data["followup"]]
    curves = data["curves"]
    intervals = data["intervals"]["estimates"]
    fig, (loss, gain, food) = panels(
        "A useful movement can become a costly habit",
        (
            "Scraping stops working",
            "Scraping starts working",
            "Food collected over the whole life",
        ),
        width=16.6,
        height=5.9,
        left=0.061,
        right=0.982,
        bottom=0.23,
        space=0.32,
    )
    for ax, first in ((loss, "rough"), (gain, "smooth")):
        past = curves[first + ".pre.probability"]
        ax.axvspan(0, len(past), color=GRAY, alpha=0.065)
        ax.axvline(len(past), color=GRAY, lw=1.0, ls=":")
        ax.plot(np.arange(len(past)), past, color=TEAL, lw=2.4)
        for role, label, color, ls in (
            ("freeze", "Frozen at change", GRAY, ":"),
            ("erase", "Reset at change", ORANGE, "--"),
            ("switch", "Continue learning", TEAL, "-"),
        ):
            key = f"{first}.{role}.probability"
            series = curves[key]
            x = np.arange(len(past), len(past) + len(series))
            ci = np.array(intervals["curve." + key]["percentiles"])
            ax.fill_between(x, *ci.T, color=color, alpha=0.13, linewidth=0)
            ax.plot(x, series, label=label, color=color, lw=2.4, ls=ls)
        ax.plot(
            [len(past) - 1, len(past)],
            [past[-1], curves[first + ".switch.probability"][0]],
            color=TEAL,
            lw=2.4,
        )
        ax.set(
            xlim=(0, 80),
            xticks=range(0, 81, 20),
            ylim=(-0.025, 1.025),
            yticks=np.arange(0, 1.01, 0.25),
            xlabel="Bouts elapsed (32 ticks each)",
        )
    loss.set_ylabel("Probability of rough-trained motor")
    food.grid(axis="x", visible=False)
    for i, (key, label) in enumerate(
        (
            ("smooth", "Smooth\nonly"),
            ("chance", "Random"),
            ("switch", "Learning"),
            ("rough", "Rough\nonly"),
        )
    ):
        for shift, color, first, desc in (
            (-0.15, VIOLET, "rough", "Stops"),
            (0.15, TEAL, "smooth", "Starts"),
        ):
            values = [run["metrics"][first + "." + key + ".total"] for run in fits]
            dots(
                food,
                i + shift,
                values,
                color,
                label=desc if i == 0 else None,
                spread=0.075,
            )
        food.text(
            i,
            -0.044,
            label,
            transform=food.get_xaxis_transform(),
            ha="center",
            va="top",
            fontsize=10,
        )
    food.set(xlim=(-0.55, 3.55), xticks=[], ylabel="Total intake")
    food.set_ylim(0, food.get_ylim()[1] * 1.1)
    food.legend(loc="upper left", frameon=False, fontsize=10)
    finish(
        fig,
        root / "bouts.png",
        "Seven follow-up pairs, 256 starts per pair. Shading gives pointwise 95% intervals over pairs. Small circles show individual pairs and solid circles their means.",
        legend=loss,
        columns=3,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("results/bouts"))
    plot(parser.parse_args().root)
