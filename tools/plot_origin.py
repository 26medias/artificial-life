"""Render individual selection histories and transfer of local chemical cues."""

import argparse
from pathlib import Path

import numpy as np

from alife.experiments.archive import load
from tools.figures import BLUE, GRAY, INK, ORANGE, TEAL, VIOLET, finish, panels

CONDITIONS = {
    "siblings": ("Siblings", TEAL),
    "mixed": ("Mixed", ORANGE),
    "isolation": ("Isolated", BLUE),
}


def series(records, arm, test):
    return np.array(
        [x for r in records if r["arm"] == arm for x in r["trials"][test]["neighbor"]]
    )


def plot(root):
    rows = load(root / "evaluation" / "summary.json")["blocks"]
    fig, (a, b, c) = panels(
        "Can a neighbor benefit from another’s experience?",
        ("Individual selection", "At the end of evolution", "Change the partner"),
        height=5.25,
        width=14.2,
        space=0.33,
        bottom=0.25,
    )
    for ax in (a, b, c):
        ax.axhline(0.5, color=GRAY, lw=1, ls="--")
    for j, (arm, (label, color)) in enumerate(CONDITIONS.items()):
        blocks = [r for r in rows if r["arm"] == arm]
        history = [
            load(root / "policies" / f"{arm}-{r['seed']}.json.gz")["report"]["history"]
            for r in blocks
        ]
        x = [s["generation"] for s in history[0]]
        curves = np.concatenate(
            [np.array([s["neighbor"] for s in h]) for h in history], axis=1
        )
        a.plot(x, curves.mean(1), color=color, label=label, lw=2.4)
        grouping = np.stack(
            [series(rows, arm, k) for k in ("coupled", "within", "across")]
        )
        ticks = np.arange(3) + (j - 1) * 0.055
        c.plot(
            ticks, grouping.mean(1), color=color, lw=2, marker=("o", "D", "^")[j], ms=6
        )
        for u, col in zip(ticks, grouping, strict=True):
            low, high = np.quantile(col, [0.25, 0.75])
            c.vlines(u, low, high, color=color, linewidth=1.6, alpha=0.75, zorder=1)
    jitter = np.random.default_rng(73)
    for i, (arm, (_label, color)) in enumerate(
        {**CONDITIONS, "standing": ("Fixed", VIOLET), "drift": ("Drift", GRAY)}.items()
    ):
        y = series(rows, arm, "coupled")
        b.scatter(
            i + jitter.uniform(-0.19, 0.19, len(y)),
            y,
            color=color,
            alpha=0.54,
            s=12,
            edgecolors="none",
        )
        b.hlines(y.mean(), i - 0.29, i + 0.29, lw=4.5, color="white", zorder=2)
        b.hlines(y.mean(), i - 0.29, i + 0.29, lw=2.3, color=INK, zorder=3)
    a.set(
        xlabel="Generation",
        ylabel="Neighbor success",
        xticks=[0, 1000, 2000, 3000],
        ylim=(0.445, 0.905),
    )
    b.set(
        xticks=range(5),
        xticklabels=["Siblings", "Mixed", "Isolated", "Fixed", "Drift"],
        ylim=(0.22, 1.045),
        xlabel="Evolution condition",
    )
    b.tick_params(axis="x", labelsize=9)
    c.set(
        xticks=range(3),
        xticklabels=["Original", "Same\npopulation", "Different\npopulation"],
        xlim=(-0.25, 2.25),
        ylim=(0.22, 1.055),
    )
    finish(
        fig,
        root / "selection.png",
        "Left shows 100-generation means. Center and right allow chemical exchange for every population. Dots show 64 population scores per condition. Vertical bars span the middle half.",
        legend=a,
        columns=3,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("results/origin"))
    plot(p.parse_args().root)
