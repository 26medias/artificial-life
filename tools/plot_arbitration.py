"""Visualize acquired link use, counterfactual memory, and lineage shares."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from alife.experiments.archive import load
from tools.figures import GRAY, ORANGE, TEAL, VIOLET, dots, finish, panels


def returns(root):
    score = load(root / "evaluation" / "summary.json")
    fits = [score["fits"][str(s)]["metrics"] for s in score["seeds"][1:]]
    fig, (choice, improvement, transfer) = panels(
        "A sensory link can help in one setting and hurt in another",
        (
            "Weight on the acquired link",
            "Two training habitats",
            "Change the encounters",
        ),
        width=16.6,
        height=5.8,
        bottom=0.22,
        left=0.063,
        space=0.33,
    )
    for ax in (choice, improvement, transfer):
        ax.grid(axis="x", visible=False)
    for ax in (improvement, transfer):
        ax.axhline(0, lw=1.2, color=GRAY, ls=":")
    for i, key in enumerate(("sparse", "crowded", "drift", "reversal")):
        for shift, gate, color, label in (
            (-0.14, "pool", TEAL, "With pools"),
            (0.14, "direct", ORANGE, "Direct"),
        ):
            values = [run[f"{key}.{gate}.weight"][0] for run in fits]
            dots(
                choice,
                i + shift,
                values,
                color,
                spread=0.085,
                label=label if i == 0 else None,
            )
            delta = [
                run[f"{key}.{gate}.net"][0] - run[f"{key}.plain.net"][0] for run in fits
            ]
            dots(transfer, i + shift, delta, color, spread=0.085)
    labels = ["Aimed", "Crowd", "Drift", "Reversed"]
    for ax in choice, transfer:
        ax.set_xticks(range(4), labels)
        ax.set_xlim(-0.5, 3.5)
    choice.set(ylabel="Mean weight during the night", ylim=(-0.03, 1.03))
    transfer.set(ylabel="Net gain over ignoring the link")
    for i, (key, label) in enumerate(
        (
            ("best", "Best fixed\nmixture"),
            ("calibrated", "Habitat\nmean"),
            ("direct", "Direct\ngate"),
        )
    ):
        diffs = [run["score.pool"][0] - run["score." + key][0] for run in fits]
        dots(improvement, i, diffs, TEAL, spread=0.1)
        improvement.text(
            i,
            -0.044,
            label,
            transform=improvement.get_xaxis_transform(),
            ha="center",
            va="top",
        )
    improvement.set(
        xlim=(-0.5, 2.5), xticks=[], ylabel="Net gain of pool gate over control"
    )
    finish(
        fig,
        root / "arbitration.png",
        "Seven follow-up motors. Open circles show individual fits and solid circles their means. Net gain counts gains minus harm and effort per 1,000 living decisions in darkness.",
        legend=choice,
    )


def memory(root):
    replay = load(root / "memory" / "summary.json")
    life = load(root / "competition" / "summary.json")
    fig, (signal, actions, competition) = panels(
        "What survives a change of surroundings?",
        ("Memory of a crowd", "Change in action probabilities", "Competing lineages"),
        width=16.4,
        height=5.9,
        left=0.062,
        bottom=0.235,
        space=0.36,
    )
    for ax, suffix in ((signal, ""), (actions, ".tv")):
        for key, color, label, style in (
            ("pool.replay.pool", TEAL, "Pools only", "-"),
            ("pool.replay.history", ORANGE, "History only", "--"),
            ("direct.replay.both", VIOLET, "Direct gate, both", ":"),
        ):
            series = key + suffix
            ci = np.array(replay["intervals"]["estimates"][series]["percentiles"])[1:]
            x = np.arange(1, len(ci) + 1)
            ax.fill_between(x, *ci.T, color=color, alpha=0.14, linewidth=0)
            ax.plot(
                x,
                replay["means"][series][1:],
                color=color,
                label=label,
                lw=2.3,
                ls=style,
            )
        ax.axhline(0, ls=":", color=GRAY, lw=1.1)
        ax.set(
            xlabel="Decisions since dusk", xlim=(1, len(ci)), xticks=[1, 12, 24, 36, 48]
        )
    signal.set_ylabel("Weight, isolated minus crowded donor")
    actions.set_ylabel("Total variation distance")
    competition.grid(axis="x", visible=False)
    competition.axhline(50, color=GRAY, lw=1.2, ls=":")
    for i, (key, text) in enumerate(
        (
            ("plain", "Ignore\nlink"),
            ("full", "Use\nfully"),
            ("calibrated", "Crowd\nmean"),
            ("direct", "Direct\ngate"),
        )
    ):
        vals = [
            50 * (1 + life["fits"][str(s)]["metrics"][key]["advantage"][-1])
            for s in life["seeds"][1:]
        ]
        dots(competition, i, vals, TEAL, spread=0.125)
        competition.text(
            i,
            -0.04,
            text,
            transform=competition.get_xaxis_transform(),
            ha="center",
            va="top",
            fontsize=10,
        )
    competition.set(
        xlim=(-0.52, 3.52), xticks=[], ylabel="Pool lineage share of time lived (%)"
    )
    finish(
        fig,
        root / "memory.png",
        "Left and center use the same future sensory stream. Shading gives pointwise 95% intervals over seven motors. Right shows separate competitions at tick 768 against each alternative.",
        legend=signal,
        columns=3,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("results/arbitration"))
    path = parser.parse_args().root
    returns(path)
    memory(path)
