"""Compare perception, memory and steering without scheduled encounters."""

import argparse
from pathlib import Path

from alife.experiments.archive import load
from tools.figures import BLUE, GRAY, ORANGE, TEAL, finish, paired_row, panels


def plot(root):
    data = load(root / "summary.json")
    fig, (time, vision, recall) = panels(
        "When food stops coming to the body",
        (
            "Still food, buffered controller",
            "Time gained from vision",
            "Time gained from recognizing food",
        ),
        width=17,
        height=5.8,
        space=0.46,
        bottom=0.245,
        left=0.094,
    )
    conditions = (
        ("Intact", "intact"),
        ("No recall", "no_recall"),
        ("Fixed readings", "no_need"),
        ("Blind", "no_vision"),
        ("Random", "random"),
        ("At rest", "rest"),
    )
    time.set_yticks(
        range(len(conditions)), [label for label, _ in reversed(conditions)]
    )
    time.set(xlabel="Steps alive out of 64", ylim=(-0.5, 5.5))
    for j, (_, condition) in enumerate(reversed(conditions)):
        paired_row(
            time,
            data,
            "buffered.still." + condition + ".lifetime",
            j,
            TEAL if j >= 2 else GRAY,
        )
    time.axhline(1.5, color=GRAY, lw=0.8)
    for axis, key, title in (
        (vision, "intact-no_vision", "Intact minus blind (steps)"),
        (recall, "specific", "Extra value of recall (steps)"),
    ):
        axis.axvline(0, lw=1, color=GRAY, ls="--")
        axis.set_yticks([6, 3, 0], ["Still", "Drifting", "Inertial"])
        axis.set(xlabel=title, ylim=(-1.5, 7.5))
        for y in (1.5, 4.5):
            axis.axhline(y, color=GRAY, lw=0.6)
        for row, body in ((6, "still"), (3, "drift"), (0, "inertial")):
            for offset, mode, label, color, marker in (
                (0.82, "buffered", "Buffered", TEAL, "o"),
                (0, "instant", "Instant", BLUE, "s"),
                (-0.82, "unfelt", "Unfelt", ORANGE, "^"),
            ):
                paired_row(
                    axis,
                    data,
                    f"{mode}.{body}.{key}.lifetime",
                    row + offset,
                    color,
                    marker=marker,
                    label=label if row == 6 else None,
                )
    finish(
        fig,
        root / "scatter.png",
        f"Extra value is the survival benefit of recall with predictable effects minus its benefit with shuffled effects. Open circles show {data['units']} held-out fits. Lines show paired 95% intervals.",
        legend=vision,
        columns=3,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("results/scatter"))
    plot(parser.parse_args().root)
