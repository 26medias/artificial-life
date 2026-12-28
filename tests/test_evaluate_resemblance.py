import unittest
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from alife.experiments import evaluate_resemblance as ev
from alife.experiments import select_resemblance as evo
from alife.experiments.archive import load, save
from alife.experiments.navigation import export
from alife.experiments.resemblance import Design
from alife.neural.navigation import Navigation, Navigator


class TransferTests(unittest.TestCase):
    def test_paired_summary_is_averaged_over_fits(self):
        def row(n):
            families = {
                k: {"visible": [n, 0] if k == "stable" else [0, 0], "hidden": [0, 0]}
                for k in ev.KINDS
            }
            tests = {
                k: {
                    s: {
                        "hit": [n, 0] if s == "stable" and k == "original" else [0, 0],
                        "first": [1, 2],
                        "approach": [0, 0],
                    }
                    for s in ev.SOURCES
                }
                for k in ev.CONDITIONS
            }
            return {"families": families, "tests": tests}

        summary = ev.summarize([row(0.5), row(1)], [503, 509])
        self.assertEqual(summary["selection"]["visible"]["changing"]["mean"], 0.375)
        self.assertEqual(summary["interaction"]["differences"], [0.25, 0.5])

    def test_archive_and_preceding_contacts(self):
        cfg = Design(populations=2, members=2, generations=1, period=3)
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "selection"
            out = root / "transfer"
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(42)
                for seed in ev.SEEDS[:2]:
                    export(
                        root / f"hybrid-{seed}.json.gz",
                        Navigator(Navigation()),
                        {"seed": seed, "method": "hybrid"},
                    )
            opts = {"seeds": (503,), "cfg": cfg}
            evo.study(root, source, "cpu", **opts)
            args = (root, source, out, "cpu")
            results = ev.study(*args, **opts)
            self.assertEqual(ev.study(*args, **opts, audit=True), results)
            file = out / "transfer-503.json.gz"
            packet = load(file)
            altered = deepcopy(packet["data"])
            altered["original"]["neutral"][0]["first"][0][0] = 1
            with self.assertRaisesRegex(ValueError, "prior encounter"):
                ev.check(cfg, altered)
            packet["settings"]["other"] = 521
            save(file, packet)
            with self.assertRaises(ValueError):
                ev.study(*args, **opts, audit=True)
