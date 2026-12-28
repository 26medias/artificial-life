import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import torch

from alife.analysis import travel
from alife.analysis.movement import longest_streak, travel_conditions
from alife.experiments import evaluate_hunt as test
from alife.experiments import hunt
from alife.experiments.archive import load, save
from alife.experiments.collective import Search, simulation
from alife.experiments.group_tests import Test as GroupTest
from alife.experiments.group_tests import lethal, movement


class TravelTests(unittest.TestCase):
    def test_window_is_inclusive_and_causal(self):
        stream = torch.tensor(
            [[-1.0, -1.0], [-1.0, 1.0], [1.0, 1.0], [1.0, 1.0], [1.0, -1.0]]
        )
        x = torch.stack([stream, torch.zeros_like(stream)], -1)
        distances = torch.tensor([[0.1, 0.5], [0.2, 0.2], [0.2, 0.2]])
        components = torch.tensor([[1.0, 1.0], [1.0, 0.75], [0.7, 1.0]])
        flags = travel_conditions(
            x,
            distances,
            components,
            window=3,
            agreement=0.9,
            separation=0.35,
            progress=0.8,
            coverage=0.75,
        )
        self.assertEqual(
            flags["moving"].tolist(), [[False, False], [False, True], [True, False]]
        )
        self.assertEqual(
            flags["connected"].tolist(), [[True, True], [True, True], [False, True]]
        )
        self.assertEqual(
            flags["close"].tolist(), [[True, False], [True, True], [True, True]]
        )
        self.assertTrue(flags["aligned"].all())
        self.assertEqual(longest_streak(flags["close"]).tolist(), [3, 2])
        self.assertEqual(longest_streak(torch.zeros(15, dtype=torch.bool)).item(), 0)
        self.assertEqual(
            longest_streak(torch.tensor([True, False, True, True, False])).item(), 2
        )
        with self.assertRaises(ValueError):
            travel_conditions(
                x,
                distances,
                components,
                window=4,
                agreement=0.9,
                separation=0.35,
                progress=0.8,
                coverage=0.75,
            )
        with self.assertRaises(ValueError):
            longest_streak(distances)
        cfg = test.Assay(steps=5, start=2, worlds=2, window=3)
        raw = travel.encode(flags)
        self.assertEqual(raw[0], "0b0b07")
        torch.testing.assert_close(travel.decode(cfg, raw), flags)
        with self.assertRaises(ValueError):
            travel.decode(cfg, ["110000", raw[1]])

    def test_exclusive_marginals_cannot_count_as_simultaneous(self):
        cfg = test.Assay(steps=7, start=3, worlds=1, window=4)
        values = torch.tensor([[True], [False], [True], [False]])
        raw = {
            "geometry": {
                "nearest_distance": [0.5],
                "polarization": [0.5],
                "nearest_alignment": [0.5],
                "largest_component": [1.0],
                "mean_neighbors": [1.0],
                "overlap_1pct": [0.0],
                "overlap_10pct": [0.0],
            },
            "flags": travel.encode(
                {
                    "close": values,
                    "aligned": ~values,
                    "moving": ~values,
                    "connected": values | ~values,
                }
            ),
            "translation": [0.4],
        }
        rows = test.movement_rows(cfg, hunt.habitat("long"), raw)
        self.assertEqual(rows["close"].item(), 0.5)
        self.assertEqual(rows["aligned"].item(), 0.5)
        self.assertEqual(rows["joint"].item(), 0.0)
        self.assertEqual(rows["longest"].item(), 0.0)
        raw["geometry"]["polarization"] = [0.995]
        with self.assertRaises(ValueError):
            test.movement_rows(cfg, hunt.habitat("long"), raw)

    def check_full_engine(self, device):
        cfg = test.Assay(worlds=14, steps=36, start=18, window=8)
        previous = GroupTest(
            seed=cfg.seed,
            worlds=cfg.worlds,
            steps=cfg.steps,
            burn_in=cfg.start,
            every=1,
        )
        arena = cfg.arena("long")
        c, h = torch.randn(2, 1, 40, device=device) * 0.55
        for mode in ("intact", "scrambled"):
            sim = simulation(replace(arena, threat=False), c, eye=mode)
            raw = test.movement(sim, cfg)
            expected = movement(sim, previous, diameter=2 * arena.radius)
            rows = test.movement_rows(cfg, arena, raw)
            for key in (*travel.METRICS, "translation"):
                torch.testing.assert_close(
                    rows[key], expected[key].cpu().double(), atol=1e-5, rtol=0
                )
            fight = hunt.build(arena, c, h, eye=mode)
            times = test.survival(fight, cfg)
            a = lethal(fight, previous)
            scores = test.survival_rows(
                cfg, arena, dict.fromkeys(test.OPPONENTS, times)
            )
            torch.testing.assert_close(
                scores["hunter"],
                cfg.steps * a["survival"].cpu().double(),
                atol=1e-5,
                rtol=0,
            )
            torch.testing.assert_close(
                scores["hunter_left"], a["terminal"].cpu().double(), atol=1e-5, rtol=0
            )
            times[0][:2] = [2, 8]
            with self.assertRaises(ValueError):
                test.survival_rows(cfg, arena, dict.fromkeys(test.OPPONENTS, times))

    def test_cpu_reference(self):
        self.check_full_engine("cpu")

    def test_cuda_reference(self):
        if not torch.cuda.is_available():
            self.skipTest("CUDA only")
        self.check_full_engine("cuda")

    def test_round_trip_and_mismatched_opponent(self):
        with tempfile.TemporaryDirectory() as db:
            root = Path(db) / "policies"
            out = Path(db) / "eval"
            seeds = (9, 13)
            reaches = ["long"]
            search = Search(generations=2, candidates=4, replicates=2, steps=4, elite=2)
            hunt.study(root, "cpu", seeds=seeds, reaches=reaches, cfg=search)

            def run(**opts):
                return test.study(
                    root,
                    out,
                    "cpu",
                    cfg=test.Assay(steps=6, start=3, window=3, worlds=5),
                    seeds=seeds,
                    reaches=reaches,
                    search=search,
                    **opts,
                )

            report = run()
            self.assertEqual(report, run(audit=True))
            path = out / "long/13-blind.json.gz"
            blob = load(path)
            blob["settings"]["weights"]["other"][0] += 1
            save(path, blob)
            with self.assertRaises(ValueError):
                run(audit=True)
