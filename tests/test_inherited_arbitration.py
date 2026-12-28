import contextlib
import io
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import torch

from alife.experiments import inherited_arbitration as h
from alife.experiments.archive import load, save

a, e = h.a, h.e
SEED = a.SEEDS[0]
SMALL = replace(h.DEFAULT, worlds=2, schedule=(48, 55), seed=174011)


class InheritedGateTests(unittest.TestCase):
    def test_exact_neutral_pair_at_initialization(self):
        models = {name: a.create(SEED, name) for name in a.MODES}
        trials = h.comparisons(0.5)
        rows = {
            k: h.measure(models, trial, SMALL.seed, SMALL)
            for k, trial in trials.items()
        }
        fits = h.d.matched(rows, SMALL, trials, h.inspect)
        for k in ("calibrated", "direct"):
            self.assertEqual(fits["metrics"][k]["advantage"], [0.0, 0.0])
            for side in ("first", "second"):
                self.assertEqual(fits["metrics"][k]["night." + side + ".weight"], [0.5])
        self.assertEqual(fits["metrics"]["plain"]["night.second.influence"], [0.0])
        self.assertEqual(fits["metrics"]["full"]["night.second.weight"], [1.0])
        rows["plain"]["changes"][1][0] = 3
        with self.assertRaises(ValueError):
            h.inspect(rows["plain"], trials["plain"], SMALL)
        with self.assertRaises(ValueError):
            h.Trial("plain", 0.5, False)

    def test_gate_and_calibration_provenance(self):
        fit = replace(a.DEFAULT, batches=1, single=4, communities=1, steps=49)
        tiny = e.Design(4, 4, 174013)
        with (
            tempfile.TemporaryDirectory() as directory,
            contextlib.redirect_stdout(io.StringIO()),
        ):
            root = Path(directory)
            a.study(root, seeds=[SEED], fit=fit)
            models, hashes = e.load_gates(root, SEED, a.d.t.ROOT, fit, "cpu")
            name = root / f"calibrate-crowded-{SEED}.json.gz"
            row = e.measure(models, "crowded", SEED, tiny)
            meta = e.settings(SEED, "crowded", None, hashes, tiny)
            save(name, {"settings": meta, "results": row})
            w = h.calibration(root, SEED, hashes, tiny)
            self.assertAlmostEqual(
                w, e.inspect(row, "crowded", SEED, tiny)["pool"]["all"]["weight"]
            )
            with self.assertRaises(ValueError):
                h.calibration(root, SEED, {**hashes, "direct": "unrelated"}, tiny)
            args = {
                "out": root / "mixed",
                "gates": root,
                "source": root,
                "seeds": [SEED],
                "fit": fit,
                "design": SMALL,
                "validation": tiny,
            }
            fits = h.study(**args)
            self.assertEqual(h.study(**args, audit=True), fits)
            self.assertAlmostEqual(fits[SEED]["calibrated"], w)
            path = args["out"] / f"direct-{SEED}.json.gz"
            data = load(path)
            data["settings"]["trial"]["swap"] = True
            save(path, data)
            with self.assertRaises(ValueError):
                h.study(**args, audit=True)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA competition replay")
    def test_gpu_population_repeats_with_newborns(self):
        models = {name: a.create(SEED, name).cuda() for name in a.MODES}
        trial = h.comparisons(0.3)["calibrated"]
        x, y = (h.measure(models, trial, SMALL.seed, SMALL) for _ in range(2))
        self.assertEqual(x, y)
        stats = h.inspect(x, trial, SMALL)
        self.assertGreater(stats["means"]["births"][-1], 0)
        self.assertAlmostEqual(stats["means"]["night.second.weight"][0], 0.3, places=6)
