"""Compare a single physical transfer with the focal learner's reading of it."""

import argparse
from pathlib import Path

import numpy as np

from alife.experiments.archive import load
from tools.figures import BLUE, GRAY, ORANGE, TEAL, VIOLET, finish, panels


def differences(root):
    parts = []
    for path in sorted(root.glob("events-*.json.gz")):
        data = load(path)["pairs"]
        mask = np.array(data["took"], dtype=bool)
        if mask.any():
            high, low = [
                np.asarray(data["branches"][key]["probe"])[mask, -1, 0, 0]
                for key in ("natural", "blocked")
            ]
            parts.append(high - low)
    return np.concatenate(parts)


def plot(root):
    s = load(root / "summary.json")
    group = s["groups"]["take"]
    d = differences(root)
    e = group["estimates"]
    if len(d) != group["units"] or not np.isclose(
        d.mean(), e["total-take"]["mean"][-1]
    ):
        raise ValueError("Check event archive and summary")
    fig, (a, b, c) = panels(
        "One success changed later choices",
        (
            "Would it try to take energy?",
            "Which part of success mattered?",
            "Individual responses varied",
        ),
        width=16.6,
        height=5.45,
        space=0.47,
        left=0.053,
        bottom=0.25,
    )
    x = np.arange(len(s["times"]))
    for key, label, color, marker, style in (
        ("natural", "Flow, success sensed", TEAL, "o", "-"),
        ("reported", "Blocked, success sensed", BLUE, "x", "--"),
        ("hidden", "Flow, failure sensed", VIOLET, "o", "-"),
        ("blocked", "Blocked, failure sensed", ORANGE, "x", "--"),
    ):
        values = np.array(group["branches"][key]["scene"])[:, 0, 0]
        a.plot(
            x,
            100 * values,
            label=label,
            marker=marker,
            c=color,
            ls=style,
            lw=1.8,
            ms=7,
            mfc="white",
            mew=1.7,
        )
    a.set(
        xticks=x,
        xticklabels=s["times"],
        ylabel="Probability in contact scene (%)",
        xlabel="Updates since the event",
        ylim=(35, 68),
    )
    b.axvline(0, color=GRAY, lw=1)
    for i, (key, color) in enumerate(
        (
            ("total", GRAY),
            ("reading_flow", TEAL),
            ("reading_blocked", BLUE),
            ("physical_reported", VIOLET),
            ("physical_absent", ORANGE),
        )
    ):
        estimate = e[f"{key}-take"]
        lo, hi = np.array(estimate["percentiles"][-1]) * 100
        b.hlines(i, lo, hi, color=color, lw=2)
        b.scatter(estimate["mean"][-1] * 100, i, c=color, zorder=3, s=38)
    b.set(
        yticks=range(5),
        yticklabels=(
            "Both",
            "Reading\nwith flow",
            "Reading\nif blocked",
            "Flow after\n‘success’",
            "Flow after\n‘failure’",
        ),
        ylim=(4.55, -0.55),
        xlabel="Effect at 1,024 updates (points)",
    )
    c.hist(d * 100, bins=np.arange(-100, 101, 5), color=BLUE, alpha=0.85)
    c.axvline(0, color=GRAY, lw=1)
    c.axvline(d.mean() * 100, color=ORANGE, lw=2, ls="--")
    c.set(
        xlabel="Flow minus blocked at 1,024 (points)",
        ylabel="Matched individuals",
        xlim=(-103, 103),
    )
    c.text(
        0.96,
        0.95,
        f"Mean {d.mean() * 100:+.1f}",
        color=ORANGE,
        va="top",
        ha="right",
        transform=c.transAxes,
    )
    finish(
        fig,
        root / "one-success.png",
        f"{len(d):,} bodies initiated a withdrawal. All probes use the same contact scene. Intervals show 95% paired bootstrap estimates. The histogram uses accurate readings on both sides.",
        legend=a,
        columns=2,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("results/first-exchange"))
    plot(parser.parse_args().root)
