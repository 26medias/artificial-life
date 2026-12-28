"""Stationary-to-mobile transfer and resumption of an unused motor."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from alife.experiments.archive import load
from tools.figures import BLUE, GRAY, ORANGE, TEAL, VIOLET, dots, finish, panels


def grouped(ax, names, heights, width=0.52):
    ax.grid(axis="x", visible=False)
    for i, name in enumerate(names):
        ax.text(
            i,
            -0.047,
            name,
            transform=ax.get_xaxis_transform(),
            ha="center",
            va="top",
            fontsize=10,
        )
    ax.set(xlim=(-width, len(names) - 1 + width), xticks=[], ylim=heights)


def transfer(root):
    tests = load(root / "evaluation" / "summary.json")
    fits = [tests["fits"][str(k)]["metrics"] for k in tests["followup"]]
    fig, (stationary, mobile, scale) = panels(
        "From opening a valve to steering a body",
        (
            "Filter choice in a fresh flow",
            "Food over a mobile lifetime",
            "Change only the intake reading",
        ),
        width=16.3,
        height=5.9,
        left=0.065,
        bottom=0.23,
        space=0.31,
    )
    for i, name in enumerate(("two", "original", "five", "stable", "rapid")):
        for dx, key, color, label in (
            (-0.21, "pool", TEAL, "Pools"),
            (0, "direct", ORANGE, "Direct"),
            (0.21, "private", VIOLET, "Private actor"),
        ):
            values = [f[name + "." + key + ".match"] for f in fits]
            dots(
                stationary,
                i + dx,
                values,
                color,
                label=label if i == 0 else None,
                spread=0.065,
            )
        chance = tests["means"][name + ".chance.match"]
        stationary.hlines(
            chance,
            i - 0.38,
            i + 0.38,
            ls=":",
            lw=2,
            color=GRAY,
            label="Random" if i == 0 else None,
        )
    grouped(stationary, ["Two", "Three", "Five", "Stable", "Rapid"], (0.15, 1))
    stationary.set_ylabel("Probability of a matching filter")
    for i, (key, color) in enumerate(
        (
            ("pool", TEAL),
            ("direct", ORANGE),
            ("private", VIOLET),
            ("values", BLUE),
            ("best", GRAY),
            ("chance", GRAY),
        )
    ):
        dots(mobile, i, [f[key + ".total"] for f in fits], color, spread=0.14)
    grouped(
        mobile,
        ["Pools", "Direct", "Private\nactor", "Moving\nmean", "Best\nfixed", "Random"],
        (74, 150),
    )
    mobile.set_ylabel("Intake, both change orders")
    for shift, fit in zip(np.linspace(-0.058, 0.058, len(fits)), fits, strict=True):
        y = [fit[k + ".total"] for k in ("half", "pool", "double")]
        scale.plot(np.arange(3) + shift, y, color=TEAL, lw=1.15, alpha=0.4)
    for i, key in enumerate(("half", "pool", "double")):
        dots(scale, i, [f[key + ".total"] for f in fits], TEAL, spread=0.058)
    grouped(scale, ["Half", "Original", "Double"], (70, 150), 0.32)
    scale.set_ylabel("Intake with the pool selector")
    finish(
        fig,
        root / "transfer-choice.png",
        "Seven follow-up fits. Sloped lines join fits across scales. Open circles show individual fits and solid circles their means. Stable and rapid flows both use three filters.",
        legend=stationary,
        columns=4,
    )


def trial(root):
    tests = load(root / "evaluation" / "summary.json")
    trials = load(root / "trial" / "summary.json")
    fig, (off, on, intervention) = panels(
        "A missed trial can delay a change of motor",
        (
            "Scraping stops working",
            "Scraping starts working",
            "One imposed trial after the change",
        ),
        width=16.6,
        height=5.85,
        left=0.063,
        bottom=0.23,
        space=0.29,
    )
    curves = tests["curves"]
    for ax, first in ((off, "rough"), (on, "smooth")):
        ax.axvspan(0, 20, color=GRAY, alpha=0.06)
        ax.axvline(20, color=GRAY, lw=1.2, ls=":")
        for mode, label, color, ls in (
            ("direct", "Direct", ORANGE, "--"),
            ("half", "Pools, half reading", VIOLET, ":"),
            ("pool", "Pools", TEAL, "-"),
        ):
            y = curves[first + "." + mode + ".rough"]
            ax.plot(np.arange(len(y)), y, color=color, lw=2.15, ls=ls, label=label)
        ax.set(
            xlim=(0, 80),
            xticks=range(0, 81, 20),
            xlabel="Bouts elapsed (32 ticks each)",
        )
    off.set_ylabel("Fraction using rough-trained motor")
    for mode, label, color, style in (
        ("trial", "Accurate report", TEAL, "-"),
        ("substitute", "Substitute", ORANGE, "--"),
        ("free", "No imposed trial", GRAY, ":"),
    ):
        y = np.array(trials["trajectories"][mode])[1:, 0]
        intervention.plot(
            np.arange(1, len(y) + 1),
            y,
            marker="o",
            ms=3,
            color=color,
            ls=style,
            lw=2.15,
            label=label,
        )
    intervention.set(
        xlim=(0.8, 11.2),
        xticks=range(1, 12, 2),
        xlabel="Free choice after the first bout",
        ylabel="Probability of rough-trained motor",
    )
    intervention.legend(
        frameon=False, loc="center right", bbox_to_anchor=(1, 0.68), fontsize=9.7
    )
    for ax in (off, on, intervention):
        ax.set(ylim=(-0.028, 1.035), yticks=np.arange(0, 1.01, 0.25))
    finish(
        fig,
        root / "trial.png",
        "Left and center show observed use across seven fits. Right shows choice probabilities in six follow-up fits with a smooth past. The two imposed trials differ only in the report of the first meal.",
        legend=off,
        columns=3,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("results/transfer-choice"))
    path = parser.parse_args().root
    transfer(path)
    trial(path)
