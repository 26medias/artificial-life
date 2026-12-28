"""Show the difference between trying an option and making use of the result."""

import argparse
from pathlib import Path

import numpy as np

from alife.experiments.archive import load
from tools.figures import BLUE, GRAY, ORANGE, TEAL, VIOLET, finish, panels

COLORS = {
    "rise": TEAL,
    "fixed": ORANGE,
    "fall": VIOLET,
    "drift": BLUE,
    "founders": GRAY,
}


def plot(root):
    est = load(root / "evaluation" / "summary.json")["estimates"]
    fig, (trials, use, gain) = panels(
        "When is it worth trying again?",
        (
            "Trying the alternative",
            "Using it when it improves",
            "What did the trials buy?",
        ),
        width=16.6,
        height=5.9,
        left=0.062,
        space=0.34,
        bottom=0.26,
    )

    def mean(k):
        return np.array(est[k]["mean"])

    use.axvline(32.5, color=GRAY, ls=":", lw=1.5)
    trials.axvline(12, color=GRAY, ls=":", lw=1.5)
    gain.axhline(0, color=GRAY, ls=":", lw=1.3)
    for arm, color in COLORS.items():
        values = 100 * mean(arm + ".trial")
        lo, hi = 100 * np.asarray(est[arm + ".trial"]["percentiles"]).T
        x = np.arange(1, 33)
        trials.fill_between(x, lo, hi, color=color, alpha=0.11, lw=0)
        trials.plot(
            x,
            values,
            color=color,
            lw=2.2,
            label=arm.title(),
            ls="-" if arm != "founders" else "--",
        )
        trials.plot(12, values[11], "o", color=color, ms=5)
        x = np.arange(1, 65)
        use.plot(
            x,
            100 * mean(arm + ".use_midpoint"),
            color=color,
            lw=2.1,
            ls="-" if arm != "founders" else "--",
        )
        group = []
        for seed in range(180101, 180105):
            rows = load(root / "evaluation" / f"{arm}-{seed}.json.gz")["measurements"]
            group.extend(
                zip(np.ravel(rows["cost"]), np.ravel(rows["feedback"]), strict=True)
            )
        cost, feedback = np.array(group).T
        gain.scatter(cost, feedback, color=color, s=13, alpha=0.36, linewidths=0)
        gain.scatter(
            cost.mean(),
            feedback.mean(),
            s=90,
            color=color,
            marker="D",
            edgecolor="white",
            lw=1.3,
            zorder=5,
        )
    trials.set(
        xlim=(1, 32),
        ylim=(0, 104),
        xticks=[1, 6, 12, 18, 24, 32],
        xlabel="Decisions since the midpoint",
        ylabel="Tried at least once (%)",
    )
    use.set(
        xlim=(1, 64),
        ylim=(-1, 104),
        xticks=[1, 16, 32, 48, 64],
        xlabel="Decision in one life",
        ylabel="Using the alternative (%)",
    )
    use.text(16, 91, "Poor", ha="center", color=GRAY)
    use.text(48, 8, "Rich", ha="center", color=GRAY)
    gain.set(
        xlabel="Food lost if it stays poor",
        ylabel="Food gained by reacting to the change",
    )
    finish(
        fig,
        root / "prospecting.png",
        "Bands resample 64 populations. The filter changes after decision 32 in the middle panel. Each dot at right is one population, each diamond a mean. Both food measures cover the last 32 decisions.",
        legend=trials,
        columns=5,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("results/prospecting"))
    plot(**vars(parser.parse_args()))
