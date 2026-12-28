"""Show the difference between competing with familiar and unfamiliar optics."""

import argparse
from pathlib import Path

import numpy as np

from alife.experiments.archive import load
from tools.figures import BLUE, GRAY, INK, TEAL, VIOLET, finish, panels


def plot(root):
    report = load(root / "evaluation/summary.json")
    fig, (pairs, detail, time) = panels(
        "Does the view during training change who wins?",
        (
            "One starting brain per line",
            "All three training histories",
            "As families compete",
        ),
        width=15.6,
        height=5.65,
        left=0.055,
        bottom=0.26,
        space=0.32,
    )
    before, after = [
        50 * (1 + np.asarray(report["by_start"][name])[1:, -1])
        for name in ("dark", "visible")
    ]
    pairs.axhline(50, color=GRAY, lw=1.2, ls=":")
    pairs.grid(axis="x", visible=False)
    for a, b in zip(before, after, strict=True):
        pairs.plot((0, 1), (a, b), lw=1.3, color=GRAY, alpha=0.7)
    for pos, x, c in ((0, before, VIOLET), (1, after, TEAL)):
        pairs.scatter(
            np.full(len(x), pos),
            x,
            s=25,
            edgecolor=c,
            facecolor="white",
            lw=1.3,
            zorder=3,
        )
    pairs.plot(
        (0, 1), (before.mean(), after.mean()), marker="D", color=INK, lw=2.4, zorder=4
    )
    pairs.set(
        xlim=(-0.26, 1.26),
        xticks=[0, 1],
        xticklabels=["Dark", "Visible"],
        ylabel="Visible-trained family share (%)",
        xlabel="Test optics",
    )
    rows = (
        np.asarray([x["interaction"][-1] for x in report["pair"]]).reshape(3, -1)[:, 1:]
        * 50
    )
    labels = [str(x)[-3:] for x in report["starts"][1:]]
    detail.axhline(0, color=GRAY, lw=1.2, ls=":")
    detail.grid(axis="x", visible=False)
    for i, x in enumerate(rows.T):
        detail.vlines(i, x.min(), x.max(), color=BLUE, alpha=0.65, lw=1.5)
        detail.scatter(
            i + np.linspace(-0.13, 0.13, len(x)),
            x,
            facecolors="white",
            edgecolors=BLUE,
            s=32,
            lw=1.3,
            zorder=3,
        )
        detail.scatter(i, x.mean(), color=INK, s=33, marker="D", zorder=4)
    detail.set(
        xticks=range(len(labels)),
        xticklabels=labels,
        xlabel="Starting brain (last three digits)",
        ylabel="Shift in share (percentage points)",
        xlim=(-0.48, len(labels) - 0.52),
    )
    t = report["ticks"]
    est = report["main"]["estimates"]
    time.axhline(50, color=GRAY, ls=":", lw=1.2)
    for key, label, color, marker in (
        ("visible", "Visible test", TEAL, "o"),
        ("dark", "Dark test", VIOLET, "s"),
    ):
        y = 50 * (1 + np.asarray(est[key]["mean"]))
        lo, hi = 50 * (1 + np.asarray(est[key]["percentiles"]).T)
        time.fill_between(t, lo, hi, color=color, alpha=0.12, linewidth=0)
        time.plot(t, y, marker=marker, lw=2.2, color=color, label=label)
    time.set(
        xticks=t, xlabel="Elapsed ticks", ylabel="Visible-trained family share (%)"
    )
    time.legend(loc="best", frameon=False, fontsize=9)
    finish(
        fig,
        root / "specialization.png",
        "Shares measure time lived. The shift is the visible-trained lineage’s share with visible peers minus its share with dark peers. Diamonds show means. Bands resample seven starting brains.",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("results/specialization"))
    plot(**vars(parser.parse_args()))
