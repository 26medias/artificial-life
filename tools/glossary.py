"""Build the browser glossary from the term tables in GLOSSARY.md."""

from __future__ import annotations

import re
from html import escape
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def anchor(label):
    return re.sub("[^a-z0-9]+", "-", label.lower()).strip("-")


def build(root=ROOT):
    text = (root / "GLOSSARY.md").read_text()
    links, sections = [], []
    for block in text.split("\n## ")[1:]:
        title, _, body = block.partition("\n")
        definitions = re.findall(r"^\| ([^|]+) \| ([^|]+) \|$", body, re.M)[2:]
        if not definitions:
            continue
        fragment = anchor(title)
        links.append(f'<a href="#{fragment}">{escape(title)}</a>')
        items = "\n".join(
            f'  <div id="{anchor(term)}"><dt>{escape(term)}</dt><dd>{escape(meaning)}</dd></div>'
            for term, meaning in definitions
        )
        sections.append(
            f'<section id="{fragment}"><h2>{escape(title)}</h2>\n'
            f"<dl>\n{items}\n</dl></section>"
        )
    if not sections or sum(s.count("<dt>") for s in sections) != text.count(
        "\n| "
    ) - 2 * len(sections):
        raise ValueError("Expected a two-column table under each glossary topic")
    page = (root / "docs/glossary.html").read_text()
    for key, values in [("topics", links), ("entries", sections)]:
        page, count = re.subn(
            rf"<!-- {key} -->.*?<!-- /{key} -->",
            lambda _, key=key, values=values: "\n".join(
                [f"<!-- {key} -->", *values, f"<!-- /{key} -->"]
            ),
            page,
            flags=re.S,
        )
        if count != 1:
            raise ValueError(f"Expected one {key} block")
    ids = re.findall(r' id="([^"]*)"', page)
    if "" in ids or len(ids) != len(set(ids)):
        raise ValueError("Glossary links must have unique names")
    return page


if __name__ == "__main__":
    (ROOT / "docs/glossary.html").write_text(build())
