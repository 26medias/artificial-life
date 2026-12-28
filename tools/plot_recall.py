"""Show how private records, other state and eye training affect escape."""

import argparse
from pathlib import Path

import numpy as np

from alife.experiments.archive import load
from tools.figures import BLUE, MUTED, ORANGE, PALE, TEAL, dots, finish, panels


def plot(root):
    data = load(root / "summary.json")
    fits = data["fits"]
    for eye in ("history", "snapshot"):
        counts = np.zeros((2, 2), dtype=int)
        for seed in data["seeds"][1:]:
            rows = load(root / f"{eye}-{seed}.json.gz")["outcomes"]["8.familiar"]
            escapes = np.asarray(rows)[:, :, 0] == 15
            original, transferred = (
                escapes[data["levels"].index(code)].astype(int)
                for code in ("----", "-+++")
            )
            np.add.at(counts, (original, transferred), 1)
        print(eye, "original × record only, contact then escape", counts.tolist())

    def values(condition, eye="history", delay=8, scene="familiar", index=0):
        return np.asarray(fits[f"{eye}.{delay}.{scene}.{condition}"])[1:, index]

    fig, (left, middle, right) = panels(
        "A single contact record can reverse an escape",
        (
            "Which parts remember injury?",
            "Does the effect persist?",
            "The first movement",
        ),
        width=15.1,
        height=5.3,
        space=0.37,
        bottom=0.25,
    )
    # Keep the three switches other than the record together for this view.
    for eye, label, color, offset, shape in (
        ("history", "Four images", TEAL, -0.12, "o"),
        ("snapshot", "One image", BLUE, 0.12, "s"),
    ):
        for x, ix in enumerate([0, 7, 8, 15]):
            y = 100 * values("combinations", eye, index=ix)
            dots(left, x + offset, y, color, shape, label=label if x == 0 else None)
        for x, (delay, scene) in enumerate(
            [(8, "familiar"), (96, "familiar"), (8, "novel"), (96, "novel")]
        ):
            dots(
                middle,
                x + offset,
                100 * values("total", eye, delay, scene),
                color,
                shape,
            )
    for axis in (left, middle):
        axis.set(xlim=(-0.45, 3.45), ylim=(-4, 105), yticks=range(0, 101, 20))
        axis.grid(axis="x", visible=False)
    left.set_xticks(range(4), ("None", "All except\nrecord", "Only\nrecord", "All"))
    left.set_ylabel("Escape (%)")
    left.set_xlabel("Familiar return after 8 blank ticks")
    middle.set_xticks(range(4), ("8\nsame", "96\nsame", "8\nnew", "96\nnew"))
    middle.set_ylabel("Injury − gain (percentage points)")
    middle.set_xlabel("Blank ticks and material on return")

    right.set(xlim=(-1.04, 1.04), ylim=(-5, 106), yticks=range(0, 101, 20))
    right.set_xticks([-1, -0.5, 0, 0.5, 1], ["−1", "−0.5", "0", "+0.5", "+1"])
    right.set_xlabel("Away    ←    expected step    →    toward")
    right.set_ylabel("Chance of any movement (%)")
    right.axvline(0, lw=1, color=MUTED)
    source = [values("gain", index=2), values("gain", index=1) * 100]
    dest = [values("injury", index=2), values("injury", index=1) * 100]
    right.plot(
        np.array([source[0], dest[0]]),
        np.array([source[1], dest[1]]),
        lw=1.5,
        color=PALE,
    )
    for (x, y), color, name, tx in (
        (source, ORANGE, "Gain", 0.62),
        (dest, TEAL, "Injury", -0.57),
    ):
        right.scatter(
            x, y, color=color, s=36, edgecolor="white", linewidth=0.8, zorder=3
        )
        right.text(tx, 7, name, color=color, ha="center", weight="bold")
    finish(
        fig,
        root / "recall.png",
        "Seven follow-up fits per eye, 512 matched trials each. Open symbols show fits and filled symbols show means. Right panel pairs the same four-image controller across both histories.",
        legend=left,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("results/recall"))
    plot(parser.parse_args().root)
