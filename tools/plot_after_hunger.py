"""Separate the persistence of a decision signal from its later consequences."""

import argparse
from pathlib import Path

import numpy as np

from alife.analysis.satiation import DELAYS
from alife.experiments.archive import load
from tools.figures import BLUE, GRAY, TEAL, finish, paired_row, panels


def plot(root):
    data = load(root / "summary.json")
    delays = data.get("delays", list(DELAYS))
    fig, (action, contact, transfer) = panels(
        "After hunger ends, does the decision still change?",
        (
            "First motor command",
            "Contact over eight steps",
            "Which state carries the effect?",
        ),
        width=16.5,
        height=5.6,
        space=0.46,
        bottom=0.24,
    )
    for axis, field, units in (
        (action, "tv", "Total variation in action probabilities"),
        (contact, "change", "Change in contact (percentage points)"),
    ):
        axis.set_xticks(delays)
        axis.set(xlabel="Common decisions after recovery", ylabel=units)
        axis.axhline(0, color=GRAY, lw=1, ls="--")
        for mode, label, color, marker in (
            ("buffered", "Buffered", TEAL, "o"),
            ("instant", "Instant", BLUE, "s"),
        ):
            item = data["estimates"][mode + ".injury." + field]
            scale = 100 if field == "change" else 1
            axis.plot(
                delays,
                scale * np.asarray(item["mean"]),
                lw=1.8,
                marker=marker,
                color=color,
                label=label,
            )
            axis.fill_between(
                delays,
                *np.multiply(item["percentiles"], scale).T,
                color=color,
                alpha=0.13,
            )
    transfer.axvline(0, color=GRAY, lw=1, ls="--")
    transfer.axhline(0.75, color=GRAY, lw=0.8)
    transfer.set(xlabel="Change in contact (percentage points)", ylim=(-0.5, 4))
    fields = (
        (0, "After 3 steps", "change", delays.index(3)),
        (1.5, "Frame share", "frame_effect", 0),
        (2.5, "Pool share", "pool_effect", 0),
        (3.5, "No delay", "change", 0),
    )
    transfer.set_yticks([r for r, *_ in fields], [v for _, v, *_ in fields])
    for y, _, key, i in fields:
        paired_row(
            transfer, data, "buffered.injury." + key, y, TEAL, index=i, scale=100
        )
    finish(
        fig,
        root / "after-hunger.png",
        f"Prior hunger minus prior low integrity on return of a harmful material. Right panel uses the buffered controller. Open circles show {data['units']} follow-up fits. Intervals are pointwise 95%.",
        legend=action,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("results/after-hunger"))
    plot(parser.parse_args().root)
