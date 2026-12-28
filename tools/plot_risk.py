"""How a remembered encounter and current need affect the next approach."""

import argparse
from pathlib import Path

from alife.experiments.archive import load
from tools.figures import BLUE, GRAY, ORANGE, TEAL, finish, paired_row, panels


def plot(root):
    data = load(root / "evaluation" / "summary.json")
    fig, (contact, causal, survival) = panels(
        "Does an injury change when a body takes a risk?",
        ("Familiar material", "Extra response to hunger", "Life among moving surfaces"),
        width=17.6,
        height=5.5,
        left=0.09,
        space=0.57,
        bottom=0.235,
    )
    key = "buffered.familiar.intact."
    for y, (cue, reading, color) in enumerate(
        (
            ("harmless", "frail", BLUE),
            ("harmless", "hungry", TEAL),
            ("injury", "frail", BLUE),
            ("injury", "hungry", TEAL),
        )
    ):
        paired_row(
            contact, data, key + cue + "." + reading + ".contact", y, color, scale=100
        )
    contact.set_yticks(
        range(4), ["Safe, frail", "Safe, hungry", "Harmful, frail", "Harmful, hungry"]
    )
    contact.axhline(1.5, lw=0.8, color=GRAY)
    contact.set(xlabel="Contact in eight steps (%)", xlim=(-4, 104), ylim=(-0.5, 3.5))

    checks = (
        ("Intact", "familiar.intact"),
        ("New material", "novel.intact"),
        ("No recall", "familiar.no_recall"),
        ("Block to motor", "familiar.no_motor_recall"),
        ("Block to gland", "familiar.no_gland_recall"),
        ("Fixed readings", "familiar.no_need"),
        ("Still image", "familiar.no_motion"),
    )
    causal.axvline(0, lw=1, ls="--", color=GRAY)
    causal.set_yticks(range(len(checks)), [a for a, b in reversed(checks)])
    for y, (_, name) in enumerate(reversed(checks)):
        paired_row(
            causal, data, "buffered." + name + ".interaction", y, ORANGE, scale=100
        )
    causal.set(
        xlabel="Harmful minus safe gap (percentage points)",
        ylim=(-0.6, len(checks) - 0.4),
    )

    lives = (
        ("Intact", "buffered.free.intact"),
        ("No recall", "buffered.free.no_recall"),
        ("Fixed readings", "buffered.free.no_need"),
        ("Still image", "buffered.free.no_motion"),
        ("Blind", "buffered.free.no_vision"),
        ("Instant", "instant.free.intact"),
        ("Unfelt", "unfelt.free.intact"),
    )
    survival.set_yticks(range(len(lives)), [a for a, b in reversed(lives)])
    for y, (_, name) in enumerate(reversed(lives)):
        paired_row(
            survival,
            data,
            name + ".lifetime",
            y,
            TEAL if name.startswith("buffered") else BLUE,
        )
    survival.axhline(1.5, lw=0.8, color=GRAY)
    survival.set(
        xlabel="Steps alive out of 64", ylim=(-0.6, len(lives) - 0.4), xlim=(-1, 65)
    )
    finish(
        fig,
        root / "risk.png",
        f"Buffered controller except for Instant and Unfelt. Gaps compare hungry with frail. Blocks interrupt recall at one destination. Open circles show {data['units']} follow-up fits, lines show paired 95% intervals.",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("results/risk"))
    plot(parser.parse_args().root)
