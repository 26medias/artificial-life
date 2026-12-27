"""Build the per-run research figure from the recorded CPU evaluations."""

import json
from pathlib import Path
from statistics import mean

from .export import SETTINGS

HEADERS = [
    "First bite",
    "Test bite",
    "No recall",
    "No hormones",
    "Fast test",
    "Safe food",
]


def values(run):
    return [
        run["first_contact_pct"],
        run["full"]["bite_pct"],
        run["amnesia"]["bite_pct"],
        run["no_hormones"]["bite_pct"],
        run["full"]["fast_bite_pct"],
        100 * run["full"]["safe_food"],
    ]


def render():
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 980 642" font-family="Arial, sans-serif" font-size="16" fill="#173833">',
        '<rect width="980" height="642" rx="14" fill="#f6f7f1"/>',
    ]

    def label(x, y, text, bold=False):
        svg.append(
            f'<text x="{x}" y="{y}" font-weight="{700 if bold else 400}">{text}</text>'
        )

    label(22, 35, "Training condition", True)
    for i, title in enumerate(HEADERS):
        label(191 + 130 * i, 35, title, True)
    for group, (key, title) in enumerate(
        zip(SETTINGS, ["Cost 4", "Cost 2", "Varied speed"], strict=True)
    ):
        scores = json.loads(Path(f"results/{key}.json").read_text())
        rows = [values(scores[f"seed{i}"]) for i in range(1, 6)]
        print(key, *(f"{mean(col):.2f}" for col in zip(*rows, strict=True)))
        for i, row in enumerate(rows):
            y = 50 + group * 181 + 33 * i
            if i == 0:
                label(22, y + 20, title, True)
            label(146, y + 20, i + 1)
            for j, v in enumerate(row):
                x = 191 + 130 * j
                color = "#74bf8e" if j == 5 else "#ffac85"
                svg.append(
                    f'<rect x="{x}" y="{y}" width="120" height="29" rx="4" fill="#e6ece6"/>'
                )
                svg.append(
                    f'<rect x="{x}" y="{y}" width="{1.2 * v:.3f}" height="29" rx="4" fill="{color}"/>'
                )
                label(x + 7, y + 20, f"{v:.2f}%")
    label(
        22,
        618,
        "Rows identify training seeds. Orange shows injury rates. Green shows food intake as a fraction of the maximum.",
    )
    return "\n".join(svg + ["</svg>"]) + "\n"


if __name__ == "__main__":
    Path("results/assay.svg").write_text(render())
