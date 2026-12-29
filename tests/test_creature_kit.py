"""Check the standalone runtime without relying on the tree outside its archive."""

import re
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless
from urllib.parse import urlsplit
from zipfile import ZipFile

from tools.package_creatures import OUT, pack


class Download(TestCase):
    def test_fresh_files_and_working_references(self):
        self.assertEqual(OUT.read_bytes(), pack())
        with ZipFile(OUT) as kit:
            names = kit.namelist()
            self.assertEqual(len(names), len(set(names)))
            nets = {
                Path(x).name for x in names if Path(x).parent == Path("docs/brains")
            }
            self.assertEqual(len(nets), 8)
            self.assertEqual(
                {Path(x).name for x in names if x.startswith("docs/brains/swimming/")},
                nets,
            )
            for name in (
                "README.md",
                "VIVARIUM.md",
                "POND.md",
                "BLOOM.md",
                "BODY_PLAN.md",
                "DETOUR.md",
            ):
                page = re.sub(r"```.*?```", "", kit.read(name).decode(), flags=re.S)
                refs = re.findall(r"\]\(([^)]+)\)", page)
                refs.extend(re.findall(r'\b(?:href|src|srcset)="([^"]+)"', page))
                for ref in refs:
                    url = urlsplit(ref)
                    if not url.scheme and url.path:
                        self.assertIn(url.path, names)
            for path in (
                "docs/vivarium.html",
                "docs/nursery.html",
                "docs/brain.html",
                "docs/brain.css",
                "docs/bloom.html",
                "docs/bloom.css",
                "docs/build.html",
                "docs/build.css",
                "docs/lineage.html",
                "docs/anatomy.html",
                "docs/anatomy.css",
                "docs/again.html",
                "docs/again.css",
                "docs/detour.html",
                "docs/detour.css",
                "docs/lineage.css",
                "docs/pond.css",
                "docs/encounter.css",
            ):
                page = kit.read(path).decode()
                refs = re.findall(r'(?:src|href)="([^"]+)"', page)
                refs.extend(re.findall(r'url\("?([^)"\s]+)"?\)', page))
                for ref in refs:
                    url = urlsplit(ref)
                    if not url.scheme and url.path:
                        self.assertIn("docs/" + url.path, names)

    @skipUnless(shutil.which("node"), "Use Node for the external host")
    def test_headless_examples_in_clean_directory(self):
        with TemporaryDirectory() as temp, ZipFile(OUT) as kit:
            kit.extractall(temp)
            for name, phrase in (
                ("visitor", "Injury same miss"),
                ("decision", "66.12%"),
                ("pond", "forget: 'bite'"),
                ("pond-family", "Dew bitten at age 1.50s"),
                ("swimming", "13 stages of training"),
                ("second-chances", "Pond 87 with network 197017"),
                ("sight", "Pip and Moss at the charge"),
                ("two-swimmers", "Who gets bitten if we warn Moss?"),
                ("firefly", '"policy":197011'),
                ("bloom", "Rooted, hide at 5"),
                ("body-plan", "Rooted Nori"),
                ("detour", "Bean, lower → no meal."),
                ("return-trips", "ate on step 103"),
                (
                    "lineage",
                    "51 descendants in generation 24. 44 still share the angle.",
                ),
            ):
                out = subprocess.check_output(
                    ["node", Path("examples") / (name + ".cjs")],
                    cwd=temp,
                    text=True,
                    timeout=35,
                )
                self.assertIn(phrase, out)
