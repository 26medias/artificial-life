"""Distribute the standalone JavaScript runtime, visual policies and examples."""

import argparse
import re
from pathlib import Path

if __package__:
    from .downloads import archive
else:
    from downloads import archive

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "creature-kit.zip"
GITHUB = "https://github.com/26medias/artificial-life/blob/main/"
SITE = "https://26medias.github.io/artificial-life/"
FILES = (
    "HOSTING.md",
    "VIVARIUM.md",
    "POND.md",
    "BLOOM.md",
    "BODY_PLAN.md",
    "DETOUR.md",
    *(
        f"results/guide/{folder}{name}.png"
        for name in (
            "build",
            "detour",
            "draw",
            "endocrine",
            "hazel",
            "inheritance",
            "sight",
            "swim",
        )
        for folder in ("", "narrow/")
    ),
    "docs/again.html",
    "docs/again.css",
    "docs/anatomy.html",
    "docs/anatomy.css",
    "docs/anatomy.js",
    "docs/anatomy-art.js",
    "docs/anatomy.json",
    "docs/again.js",
    "docs/trip-memory.js",
    "docs/return-trips.json",
    "examples/return-trips.cjs",
    "docs/detour.html",
    "docs/detour.css",
    "docs/detour.js",
    "docs/detour-world.js",
    "docs/detour-art.js",
    "docs/detours.json",
    "docs/moss.webp",
    "examples/detour.cjs",
    "docs/lineage.html",
    "docs/lineage.css",
    "docs/lineage.js",
    "docs/angles-world.js",
    *(f"docs/ancestry/{n}.json" for n in ["shores", *range(1, 17)]),
    "docs/build.html",
    "docs/build.css",
    "docs/build.js",
    "docs/body-data.json",
    "docs/body-plan.js",
    "docs/bloom.html",
    "docs/bloom.css",
    "docs/bloom.js",
    "docs/bloom-art.js",
    "docs/bloom-data.json",
    "docs/bloom-world.js",
    "docs/feeding-brain.js",
    "docs/feeding-brain.json",
    "docs/feeder-art.js",
    "docs/creature-brain.js",
    "docs/brain.html",
    "docs/brain.css",
    "docs/brain.js",
    "docs/second-chances.js",
    "docs/signal-view.js",
    "docs/quiet-returns.json",
    "examples/second-chances.cjs",
    "docs/swimming.js",
    "docs/swimming-view.js",
    "docs/swimming-results.json",
    "examples/swimming.cjs",
    "docs/timing.json",
    "docs/firefly-world.js",
    "docs/firefly-view.js",
    "docs/pond-decision.js",
    "docs/surface-eye.js",
    "docs/vision.wasm",
    "docs/living-world.js",
    "docs/decision-probe.js",
    "docs/vivarium.html",
    "docs/pond.js",
    "docs/pond-world.js",
    "docs/pond-lab.js",
    "docs/pond-family.js",
    "examples/pond-family.cjs",
    "docs/pond-sight.js",
    "docs/two-swimmers.js",
    "docs/chase-view.js",
    "docs/chase-study.js",
    "docs/two-swimmers.json",
    "examples/two-swimmers.cjs",
    "docs/sight.css",
    "docs/sight-view.js",
    "docs/sight-art.js",
    "examples/sight.cjs",
    "docs/pond-art.js",
    "docs/pond.css",
    "docs/pond.webp",
    "docs/type/dm-sans.woff2",
    "docs/type/dm-sans-OFL.txt",
    "docs/type/fraunces.woff2",
    "docs/type/fraunces-it.woff2",
    "docs/type/fraunces-OFL.txt",
    "docs/nursery.html",
    "docs/nursery-scene.js",
    "docs/family-tree.json",
    "docs/encounter.css",
    "docs/encounter.js",
    "docs/vivarium.js",
    "docs/vivarium-worker.js",
    "docs/vivarium-art.js",
    "docs/vivarium.css",
    "docs/mark.svg",
    "examples/decision.cjs",
    "examples/visitor.cjs",
    "examples/vivarium.cjs",
    "examples/pond.cjs",
    "examples/timing.cjs",
    "examples/firefly.cjs",
    "examples/bloom.cjs",
    "examples/body-plan.cjs",
    "examples/lineage.cjs",
    "examples/family-tree.cjs",
    *(
        f"docs/brains/{folder}{n}.json"
        for n in (197011, 197017, 197029, 197037, 197049, 197061, 197071, 197079)
        for folder in ("", "swimming/")
    ),
)


def entry(root, path):
    data = (root / path).read_bytes()
    target = path
    if path.endswith(".md"):
        # Preserve working local links within the small kit. Research papers,
        # sources and verification tools stay in the complete repository.
        def reference(m):
            ref = m[1]
            if ref.startswith(("https://", "http://", "#")):
                return m[0]
            if ref.split("#")[0] in FILES:
                return "](" + ref.replace("HOSTING.md", "README.md", 1) + ")"
            return f"]({GITHUB}{ref})"

        data = re.sub(r"\]\(([^)]+)\)", reference, data.decode()).encode()
        if path == "HOSTING.md":
            target = "README.md"
    if path in (
        "docs/vivarium.html",
        "docs/nursery.html",
        "docs/brain.html",
        "docs/bloom.html",
        "docs/build.html",
        "docs/lineage.html",
        "docs/detour.html",
        "docs/again.html",
        "docs/anatomy.html",
        "docs/encounter.js",
    ):
        data = data.replace(b'href="index.html', f'href="{SITE}'.encode())
        data = data.replace(b'href="inspect.html', f'href="{SITE}inspect.html'.encode())
        data = data.replace(
            b'href="glossary.html', f'href="{SITE}glossary.html'.encode()
        )
    return target, data


def pack(root=ROOT):
    return archive(entry(root, k) for k in FILES)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    raw = pack()
    if args.check:
        if raw != args.out.read_bytes():
            parser.error("Regenerate the kit from the current runtime and weights")
    else:
        args.out.write_bytes(raw)
    print(len(raw), "bytes")
