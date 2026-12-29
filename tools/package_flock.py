"""Pack the unmodified steering weights from study 65 for the browser host."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FITS = ROOT / "results" / "pressures" / "policies"
OUT = ROOT / "docs" / "flock-weights.json"
KINDS = ("both", "capture", "starve", "occluded")


def pack():
    data = {"format": "alife.flock.v1", "brains": {}}
    for seed in range(175101, 175109):
        bank = {}
        for kind in KINDS:
            row = json.loads((FITS / f"{kind}-{seed}.json").read_text())
            opts = row["settings"]
            for key in ("arena", "ground", "cover"):
                if data.setdefault(key, opts[key]) != opts[key]:
                    raise ValueError(f"Unequal {key} across policies")
            if (
                opts["regime"] != kind
                or opts["seed"] != seed
                or len(row["weights"]) != 50
                or len(opts["hunter"]) != 40
                or bank.setdefault("hunter", opts["hunter"]) != opts["hunter"]
            ):
                raise ValueError(f"Incompatible {kind} brain {seed}")
            bank[kind] = row["weights"]
        data["brains"][str(seed)] = bank
    return json.dumps(data, allow_nan=False, separators=(",", ":")) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    data = pack()
    if args.check:
        if OUT.read_text() != data:
            parser.error(
                "Rebuild the browser weights with python -m tools.package_flock"
            )
    else:
        OUT.write_text(data)
    print(f"{len(data)} bytes")
