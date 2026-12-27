"""Portable weights for the research viewer, usable offline via file://."""

import json
from pathlib import Path

SETTINGS = ("cost4", "cost2", "varied")


def export(root=Path("runs"), output=Path("docs/weights.js")):
    policies = {}
    for setting in SETTINGS:
        policies[setting] = {}
        for i in range(1, 6):
            seed = f"seed{i}"
            state = json.loads((root / setting / f"{seed}.json").read_text())
            policies[setting][seed] = {
                k: v
                for k, v in state.items()
                if not k.startswith(("critic", "log_std"))
            }
    output.write_text(
        "const policies = " + json.dumps(policies, separators=(",", ":")) + ";\n"
    )


def read_bundle(path="docs/weights.js"):
    text = Path(path).read_text()
    return json.loads(text.strip().removeprefix("const policies = ").removesuffix(";"))


def scores():
    data = {
        key: json.loads(Path(f"results/{key}.json").read_text()) for key in SETTINGS
    }
    Path("docs/scores.js").write_text("const scores = " + json.dumps(data) + ";\n")


if __name__ == "__main__":
    export()
    scores()
