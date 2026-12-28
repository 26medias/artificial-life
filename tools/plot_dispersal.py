"""Individual selection on survival, movement and access to peer information."""

import argparse
from pathlib import Path

from alife.experiments.archive import load
from tools.figures import BLUE, GRAY, ORANGE, TEAL, VIOLET, finish, panels

GROUPS = (
    ("direct", "together", TEAL, "o", "Direct, together"),
    ("direct", "dispersed", BLUE, "s", "Direct, dispersed"),
    ("interference", "together", ORANGE, "^", "Interference, together"),
    ("interference", "dispersed", VIOLET, "D", "Interference, dispersed"),
)


def plot(root):
    main = load(root / "evaluation" / "summary.json")["summary"]
    focal = load(root / "focal" / "summary.json")
    fig, (a, b, c) = panels(
        "Who benefits from peer vision?",
        (
            "Motion without a pursuer",
            "Whole group under pursuit",
            "One individual under pursuit",
        ),
        width=16.8,
        height=5.75,
        left=0.06,
        bottom=0.265,
        space=0.31,
    )
    for ax in (b, c):
        ax.axhline(0, ls="--", lw=1, color=GRAY)
        ax.grid(axis="x", visible=False)

    for i, (attack, placement, color, marker, label) in enumerate(GROUPS):
        data = main[attack]["by_placement"][placement]["usual"]
        p, d = data["polarization"], data["nearest_distance"]
        a.scatter(
            d["values"],
            p["values"],
            color=color,
            marker=marker,
            s=19,
            alpha=0.45,
            linewidth=0,
        )
        a.scatter(
            d["mean"],
            p["mean"],
            color=color,
            marker=marker,
            s=104,
            edgecolor="white",
            zorder=3,
            label=label,
        )
        effects = main[attack]["effects"][placement]
        field = focal[f"{attack}-{placement}"]["effects"]
        for ax, pair in (
            (b, [effects["usual_minus_" + k]["ticks"] for k in ("masked", "blind")]),
            (
                c,
                [
                    field[f"192-{k}-focal"]
                    for k in ("all-minus-others", "alone-minus-none")
                ],
            ),
        ):
            for t, record in enumerate(pair):
                x = t + (i - 1.5) * 0.155
                ax.vlines(x, *record["percentiles"], lw=1.9, color=color)
                ax.scatter(
                    x,
                    record["mean"],
                    marker=marker,
                    s=65,
                    color=color,
                    edgecolor="white",
                    lw=0.8,
                    zorder=4,
                )
    a.set(
        xlim=(0.09, 0.9),
        ylim=(0, 1.01),
        xlabel="Nearest center distance",
        ylabel="Heading agreement",
    )
    b.set(
        xticks=[0, 1],
        xticklabels=["Mask at test", "Evolve masked"],
        xlabel="Comparator without peer readings",
        ylabel="Extra ticks alive per body",
    )
    c.set(
        xticks=[0, 1],
        xticklabels=["All see peers", "Peers masked"],
        xlabel="Companions' senses",
        ylabel="Extra ticks from own peer vision",
    )
    for ax in (b, c):
        ax.set(xlim=(-0.425, 1.425), ylim=(-9, 17.5), yticks=[-5, 0, 5, 10, 15])
    finish(
        fig,
        root / "competition.png",
        "Small points show 32 populations per treatment. Large points show means. Bars show paired 95% bootstrap intervals. The individual test uses fresh arenas and stronger collision correction.",
        legend=a,
        columns=4,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("results/dispersal"))
    plot(p.parse_args().root)
