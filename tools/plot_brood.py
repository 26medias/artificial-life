"""Selection on a signed learning rate and the fate of reproducing populations."""

import argparse
from pathlib import Path

import numpy as np

from alife.experiments.archive import load
from tools.figures import BLUE, GRAY, ORANGE, TEAL, finish, panels

SETTINGS = ("anchor", "stride", "flow", "scarce")
LABELS = ("Anchored", "Moving", "Food moves", "Scarce")


def plot(root):
    data = load(root / "populations" / "summary.json")
    estimates = data["estimates"]
    fig, (time, shift, survival) = panels(
        "A learning rate can evolve from zero",
        (
            "Anchored at 30% renewal",
            "Change in the inherited rate",
            "Populations still alive",
        ),
        width=16.3,
        height=5.5,
        bottom=0.25,
        space=0.34,
    )
    ticks = data["ticks"]
    time.set_xticks(range(len(ticks)), ticks, rotation=25)
    time.axhline(0, ls="--", color=GRAY, lw=1)
    time.set(xlabel="Decisions", ylabel="Last living mean")
    for label, key, color, marker in (
        ("Expressed", "active.last_plasticity", TEAL, "o"),
        ("Silent", "silent.last_plasticity", ORANGE, "s"),
        ("Neutral marker", "active.last_marker", BLUE, "^"),
    ):
        values = estimates["immediate.anchor." + key]
        x = np.arange(len(ticks))
        time.plot(x, values["mean"], marker=marker, color=color, label=label)
        time.fill_between(
            x, *np.asarray(values["percentiles"]).T, color=color, alpha=0.13
        )
    y = np.arange(len(SETTINGS))[::-1]
    shift.set_yticks(y, LABELS)
    survival.set_yticks(y, LABELS)
    shift.axvline(0, ls="--", color=GRAY, lw=1)
    shift.set(xlabel="Expressed minus silent", ylim=(-0.55, 3.55))
    survival.set(
        xlabel="Occupied after 2,048 decisions (%)", ylim=(-0.55, 3.55), xlim=(-3, 104)
    )
    for row, setting in zip(y, SETTINGS, strict=True):
        group = "immediate." + setting + "."
        key = group + "active-silent.last_plasticity"
        item = estimates[key]
        fits = np.asarray(data["fits"][key])[len(data["development"]) :, -1]
        shift.scatter(
            fits,
            row + np.linspace(-0.24, 0.24, len(fits)),
            s=21,
            facecolors="white",
            edgecolors=TEAL,
            zorder=3,
        )
        shift.hlines(row, *item["percentiles"][-1], color=TEAL, lw=2.8, zorder=4)
        shift.scatter(item["mean"][-1], row, s=44, color=TEAL, zorder=5)
        for offset, key, color, marker in (
            (0.11, "active", TEAL, "o"),
            (-0.11, "silent", ORANGE, "s"),
        ):
            item = estimates[group + key + ".occupied"]
            survival.hlines(
                row + offset,
                *np.multiply(item["percentiles"][-1], 100.0),
                color=color,
                lw=2,
            )
            survival.scatter(
                100.0 * item["mean"][-1],
                row + offset,
                color=color,
                marker=marker,
                s=40,
                zorder=4,
            )
    finish(
        fig,
        root / "brood.png",
        "Immediate controller. Scarce ground restores 25% each step, the other settings 30%. Open circles are the 12 follow-up fits. Intervals use paired resampling of these fits.",
        legend=time,
        columns=3,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("results/brood"))
    plot(parser.parse_args().root)
