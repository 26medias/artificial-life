"""Make a small reproducible Python-only kit, without generated measurements."""

import argparse
from io import BytesIO
from pathlib import Path
from zipfile import ZIP_STORED, ZipFile, ZipInfo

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
    out = BytesIO()
    with ZipFile(out, "w", compression=ZIP_STORED) as archive:
        for k in FILES:
            data = (root / k).read_bytes()
            target = "README.md" if k == "PROBES.md" else k
            info = ZipInfo(target)
            info.create_system = 3
            info.external_attr = 0o100644 << 16
            archive.writestr(info, data)
    return out.getvalue()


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
