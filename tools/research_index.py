"""Build the searchable static index from the reports in research/README.md."""

from __future__ import annotations

import argparse
import re
from html import escape
from pathlib import Path
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[1]
BASE = "https://github.com/26medias/artificial-life"
PATHS = {
    "injury": (
        "Learning from harm",
        (
            9,
            51,
            53,
            77,
            57,
            55,
            101,
            103,
            88,
            107,
            105,
            106,
            112,
            113,
            114,
            119,
            120,
            121,
            122,
            123,
        ),
        "Start with a single injury. Separate what the eye predicts, what memory stores and what happens when a learned dodge fails.",
    ),
    "movement": (
        "Learning to move",
        (26, 27, 28, 29, 34, 35, 118, 119),
        "Follow an unfamiliar motor through a reversal, then ask whether a body can learn when to forget and which action to reinforce.",
    ),
    "flocking": (
        "Flocking",
        (6, 18, 42, 65, 70, 72, 75, 74, 82),
        "Distinguish alignment from staying together. Compare a search over whole groups with generations of births and deaths in competing families.",
    ),
    "inheritance": (
        "Inheritance",
        (11, 24, 37, 38, 39, 84, 85, 87, 91, 92, 105, 106, 112, 116, 123),
        "Follow changes in memory capacity, appearance and the signals that reinforce a parent’s actions. Test descendants on fresh ground.",
    ),
    "hunger": (
        "Hunger and injury",
        (78, 79, 80, 81, 83, 84, 85, 86, 87, 88, 89, 90, 93, 107, 114, 115, 116),
        "Follow a memory of a harmless meal from the next bite to the next generation. Test when learning helps a parent provide for more offspring despite a shorter life.",
    ),
    "routes": (
        "Route memory",
        (94, 95, 96, 97, 98, 99, 100, 102, 104, 108, 109, 110, 111, 117, 118),
        "Empty one store and see which experiences help a body find food. Then drain both, let it explore and take its learned policy off the grid.",
    ),
    "senses": (
        "Sight and smell",
        (58, 59, 60, 61, 63, 64, 101, 103, 115, 117, 118, 121),
        "Follow a sensory association from training to private experience. Test it in darkness and find out when it hurts a lineage.",
    ),
}
TOPICS = {
    "Bodies and senses": (1, 2, 4, 5, 21, 51, 52, 58, 103, 115, 117, 121),
    "Learning and memory": (
        3,
        7,
        10,
        17,
        19,
        23,
        26,
        45,
        49,
        60,
        61,
        67,
        68,
        69,
        73,
        77,
        81,
        83,
        94,
        95,
        96,
        97,
        98,
        107,
        108,
        112,
        113,
        114,
        118,
        119,
        122,
        123,
    ),
    "Internal signals": (8, 12, 20, 28, 34, 35, 47, 55, 64, 76, 78, 79, 89, 120),
    "Movement and survival": (
        6,
        9,
        13,
        18,
        25,
        42,
        43,
        46,
        48,
        53,
        57,
        59,
        66,
        80,
        88,
        90,
        99,
        100,
        102,
        104,
        109,
        110,
        111,
    ),
    "Social behavior": (
        14,
        16,
        22,
        30,
        31,
        33,
        36,
        39,
        40,
        41,
        62,
        65,
        72,
        75,
        82,
        93,
        101,
    ),
    "Evolution": (
        11,
        15,
        24,
        27,
        29,
        32,
        37,
        38,
        44,
        50,
        54,
        56,
        63,
        70,
        71,
        74,
        84,
        85,
        86,
        87,
        91,
        92,
        105,
        106,
        116,
    ),
}
# Each preview opens on one documented trial. Estimates come from the report.
REPLAYS = {
    6: "free-3001",
    9: "encounter-contact-503",
    10: "priors-independent-503",
    11: "community-503",
    13: "motion-fast-601",
    25: "pursuit-fast-521",
    26: "motor-reversal",
    28: "motor-regulated",
    33: "exchange-success",
    37: "resemblance-frequent",
    42: "optics-short",
    43: "grazing-transfer",
    44: "succession-mixed",
    46: "anticipation-swap",
    53: "escape-preview",
    57: "passing-161037",
    59: "nocturnal-dusk",
    62: "overlays",
    64: "arbitration-injury",
    65: "surface-peers",
    66: "surface-disk",
    68: "choice-report",
    70: "mixed-travel",
    77: "recall",
    80: "roaming",
    88: "risk",
}
LINK = re.compile(r"\[([^\]]+)\]\(([^)]+)\)")
HEADING = re.compile(r"^## (\d+) · (.+)$", re.M)


def entries(text):
    """Parse the log's question, first paragraph and supporting links."""
    heads = list(HEADING.finditer(text))
    for i, head in enumerate(heads):
        n = int(head[1])
        if n != i + 1:
            raise ValueError(f"Expected consecutive study numbers at {head[0]}")
        end = heads[i + 1].start() if i + 1 < len(heads) else len(text)
        block = text[head.end() : end].strip()
        summary = block.split("\n\n", 1)[0]
        refs = [url for _, url in LINK.findall(block) if not urlsplit(url).scheme]
        summary = LINK.sub(r"\1", summary).replace("**", "").replace("`", "")
        reports = list(
            dict.fromkeys(
                k.split("#")[0]
                for k in refs
                if k.split("#")[0].endswith(".md") and "/" not in k
            )
        )
        results = [k.split("#")[0] for k in refs if k.startswith("../results/")]
        # A protocol may be public before there are results to index.
        if not results and reports and all(r.endswith("-design.md") for r in reports):
            continue
        if not results or (not reports and n != 1) or summary.startswith("["):
            raise ValueError(f"Study {n} needs a result summary, report and data")
        yield n, head[2], summary, reports, results[0]


def resource(path, root):
    target = (root / "research" / path).resolve()
    rel = target.relative_to(root)
    if not target.exists():
        raise ValueError(f"Missing resource {rel}")
    link = "tree" if target.is_dir() else "blob"
    return f"{BASE}/{link}/main/{rel.as_posix()}"


def render(root=ROOT):
    rows = list(entries((root / "research" / "README.md").read_text()))
    topics = {n: k for k, items in TOPICS.items() for n in items}
    if len(topics) != sum(map(len, TOPICS.values())) or set(topics) != {
        row[0] for row in rows
    }:
        raise ValueError("Assign every study to one topic in tools/research_index.py")
    html = []
    for n, title, summary, reports, results in reversed(rows):
        if n == 1:
            link = (
                resource("README.md", root)
                + "#01--can-the-same-lifecycle-support-unlike-bodies-and-worlds"
            )
        else:
            link = resource(reports[0], root)
        links = {"Read study ↗": link}
        if len(reports) > 1:
            links["Design ↗"] = resource(reports[1], root)
        links["Data ↗"] = resource(results, root)
        if n == 51:
            links["Test the eye →"] = "vision.html"
        if n == 52:
            links["Move the eye →"] = "aperture.html"
        if n == 65:
            links["Scatter a flock →"] = "flock.html"
        if n == 80:
            links["Change Nori’s body →"] = "bloom.html"
        if n == 94:
            links["Inspect routes →"] = "routes.html"
        if n == 101:
            links["Change the observation →"] = "witness.html"
        if n == 107:
            links["Visit a population →"] = "nursery.html"
        if n == 108:
            links["Change the approach →"] = "returns.html"
        if n == 114:
            links["Be the visitor →"] = "vivarium.html?firefly=Pip"
        if n == 115:
            links["Change the arms →"] = "build.html?arms=11111111"
        if n == 116:
            links["Follow a family →"] = "lineage.html#families"
        if n == 117:
            links["Move the logs →"] = "detour.html"
        if n == 118:
            links["Give Hazel another try →"] = "again.html"
        if n == 119:
            links["Rewind training →"] = "brain.html#training"
        if n == 120:
            links["Test a signal →"] = "brain.html#signals"
        if n == 121:
            links["Move Moss →"] = "vivarium.html?eye=0"
        if n == 122:
            links["Run both chases →"] = "vivarium.html?chase=12"
        if n == 123:
            links["Meet the family →"] = "vivarium.html?family=Dew"
        if n in REPLAYS:
            record = REPLAYS[n] + ".json"
            if not (root / "docs" / "records" / record).is_file():
                raise ValueError(f"Missing example for {n}")
            links["Replay →"] = f"inspect.html?record={record}"
        anchors = "\n".join(
            f'            <a href="{escape(url)}">{label}</a>'
            for label, url in links.items()
        )
        html.append(f"""        <details class="study" id="study-{n}">
          <summary>
            <span class="number">{n:02d}</span>
            <span class="question">{escape(title)}</span>
            <span class="topic">{escape(topics[n])}</span>
          </summary>
          <p>{escape(summary)}</p>
          <div class="sources">
{anchors}
          </div>
        </details>""")
    options = "".join(f"<option>{escape(name)}</option>" for name in TOPICS)
    return len(rows), options, "\n".join(html)


def build(page, root=ROOT):
    # The standalone pond and the opening of the research site have the
    # same accessible controls. Keep a single source of authorable markup.
    pond = (root / "docs/vivarium.html").read_text()
    for region in ("pond assets", "pond experience"):
        block = re.compile(rf"<!-- {region} -->.*?<!-- /{region} -->", re.S)
        match = block.search(pond)
        if not match or not block.search(page):
            raise ValueError(f"Missing {region} region")
        shared = match[0].replace('href="index.html#', 'href="#')
        page = block.sub(lambda _, shared=shared: shared, page)
    count, options, studies = render(root)
    paths = []
    for slug, (title, sequence, note) in PATHS.items():
        if (
            not sequence
            or len(set(sequence)) != len(sequence)
            or any(f'id="study-{n}"' not in studies for n in sequence)
        ):
            raise ValueError(f"Invalid study list in {slug}")
        keys = " ".join(map(str, sequence))
        paths.append(
            f'<button type="button" data-path="{escape(slug)}" data-studies="{keys}" '
            f'data-note="{escape(note)}" aria-pressed="false">{escape(title)}</button>'
        )
    for key, content in (
        ("count", str(count)),
        ("topics", options),
        ("paths", "\n          " + "\n          ".join(paths) + "\n          "),
        ("studies", "\n" + studies + "\n        "),
    ):
        pattern = re.compile(rf"(<!-- {key} -->).*?(<!-- /{key} -->)", re.S)
        page, hits = pattern.subn(
            lambda m, content=content: m[1] + content + m[2], page
        )
        if not hits:
            raise ValueError(f"Missing {key} region in index.html")
    return page


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    index = ROOT / "docs" / "index.html"
    old = index.read_text()
    html = build(old)
    if args.check:
        if html != old:
            p.error("Refresh the study index with python -m tools.research_index")
    else:
        index.write_text(html)
    print(html.count('class="study"'), "indexed studies")
