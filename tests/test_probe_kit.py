"""Verify the published download with no project install or third-party packages."""

import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from zipfile import ZipFile

from tools.package_probes import OUT, pack


class Download(TestCase):
    def test_use_from_clean_directory(self):
        self.assertEqual(OUT.read_bytes(), pack())
        with TemporaryDirectory() as temp, ZipFile(OUT) as kit:
            kit.extractall(temp)
            self.assertTrue((Path(temp) / "README.md").is_file())
            env = {k: v for k, v in os.environ.items() if not k.startswith("PYTHON")}

            def run(*args):
                return subprocess.check_output(
                    [sys.executable, "-S", "-m", *args],
                    text=True,
                    cwd=temp,
                    env=env,
                    timeout=30,
                )

            lines = run("examples.site_agent")
            self.assertIn("Current need", lines)
            self.assertEqual(lines.count("score +100.0"), 3)
            self.assertEqual(lines.count("score   +0.0"), 6)
            self.assertIn(
                "last score=0.0000",
                run(
                    "alife.probes.sites",
                    "--dimension",
                    "3",
                    "--shape",
                    "diagonal",
                    "--seed",
                    "927104",
                ),
            )
            self.assertIn(
                "continue side score=0.0000",
                run("alife.probes.approaches", "--seed", "947104"),
            )
