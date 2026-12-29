"""Make a small reproducible Python-only kit, without generated measurements."""

import argparse
from pathlib import Path

if __package__:
    from .downloads import archive
else:
    from downloads import archive

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "return-test.zip"
FILES = (
    "PROBES.md",
    "alife/__init__.py",
    "alife/probes/__init__.py",
    "alife/probes/sites.py",
    "alife/probes/approaches.py",
    "examples/__init__.py",
    "examples/site_agent.py",
)


def pack(root=ROOT):
    return archive(
        ("README.md" if k == "PROBES.md" else k, (root / k).read_bytes()) for k in FILES
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    blob = pack()
    if args.check:
        if args.out.read_bytes() != blob:
            parser.error("The download no longer matches the test code")
    else:
        args.out.write_bytes(blob)
    print(len(blob), "bytes")
