"""Verify the navigation between reports, recorded examples and source data."""

import json
import re
import struct
import unittest
from html import unescape
from urllib.parse import parse_qs, unquote, urlsplit

from tools.glossary import build as glossary
from tools.research_index import REPLAYS, ROOT, build, entries, resource


def anchors(markdown):
    for line in re.findall(r"^#+ (.+)$", markdown, re.M):
        yield re.sub(r"[^\w -]", "", line.lower().strip()).replace(" ", "-")


class ResearchTests(unittest.TestCase):
    def test_browser_glossary_matches_the_reader_guide(self):
        self.assertTrue(
            (ROOT / "docs/glossary.html").read_text() == glossary(),
            "Refresh glossary terms with python -m tools.glossary",
        )

    def test_study_index_matches_reports_and_catalog(self):
        page = (ROOT / "docs/index.html").read_text()
        self.assertTrue(
            page == build(page),
            "Refresh the study index with python -m tools.research_index",
        )
        catalog = json.loads((ROOT / "docs/records/catalog.json").read_text())
        names = {row["file"] for row in catalog}
        self.assertEqual(len(names), len(catalog))
        for file in names:
            self.assertTrue((ROOT / "docs/records" / file).is_file())
        for n, name in REPLAYS.items():
            self.assertIn(f'id="study-{n}"', page)
            self.assertIn(name + ".json", names)

    def test_no_results_assigned_to_design_only_entries(self):
        md = "## 01 · Planned\n\n[Protocol](test-design.md)"
        self.assertEqual(list(entries(md)), [])
        with self.assertRaises(ValueError):
            list(entries(md.replace("01", "03")))
        with self.assertRaises(ValueError):
            resource("../../elsewhere", ROOT)

    def test_diagrams_have_readable_alternatives(self):
        docs = [*ROOT.glob("*.md"), *(ROOT / "research").glob("*.md")]
        diagrams = [
            (doc, figure)
            for doc in docs
            for figure in re.findall(r"<picture>(.*?)</picture>", doc.read_text(), re.S)
        ]
        self.assertIn(ROOT / "README.md", {doc for doc, _ in diagrams})
        for doc, diagram in diagrams:
            image = dict(re.findall(r'(\w+)="([^"]*)"', diagram))
            with self.subTest(document=doc.name, figure=image.get("src")):
                self.assertTrue(image["alt"].strip())
                self.assertIn("max-width", image["media"])
                wide, narrow = (doc.parent / image[k] for k in ("src", "srcset"))
                self.assertEqual(wide.name, narrow.name)
                for path, portrait in ((wide, False), (narrow, True)):
                    with path.open("rb") as png:
                        header = png.read(24)
                    self.assertTrue(header.startswith(b"\x89PNG\r\n\x1a\n"))
                    width, height = struct.unpack(">II", header[16:])
                    self.assertEqual(height > width, portrait, path)

    def test_relative_references_and_shared_recordings(self):
        docs = [*ROOT.glob("*.md"), *(ROOT / "research").glob("*.md")]
        for doc in docs:
            markup = re.sub(r"```.*?```", "", doc.read_text(), flags=re.S)
            refs = re.findall(r"\[[^\]]*\]\(([^)]+)\)", markup)
            # Responsive README figures use linked HTML pictures.
            refs.extend(
                unescape(url)
                for url in re.findall(r'\b(?:href|src|srcset)="([^"]+)"', markup)
            )
            for ref in refs:
                url = urlsplit(ref)
                msg = f"{doc.name} links to {ref}"
                if url.netloc == "26medias.github.io" and url.path.startswith(
                    "/artificial-life/"
                ):
                    suffix = url.path.removeprefix("/artificial-life/")
                    target = ROOT / "docs" / (suffix or "index.html")
                    args = parse_qs(url.query)
                    if "record" in args:
                        path = ROOT / "docs/records" / args["record"][0]
                        self.assertTrue(path.is_file(), msg)
                        if "tick" in args:
                            frames = json.loads(path.read_text())["panels"][0]["frames"]
                            self.assertIn(
                                int(args["tick"][0]), [f[0] for f in frames], msg
                            )
                elif url.scheme:
                    continue
                else:
                    target = doc.parent / unquote(url.path) if url.path else doc
                self.assertTrue(target.exists(), msg)
                if target.suffix == ".md" and url.fragment:
                    self.assertIn(
                        unquote(url.fragment), list(anchors(target.read_text())), msg
                    )
                if target.suffix == ".html" and url.fragment:
                    self.assertIn(f'id="{url.fragment}"', target.read_text(), msg)
