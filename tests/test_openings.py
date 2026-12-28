import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import torch

from alife.experiments import openings as o
from alife.habitats.openings import Openings, Risks, resolve
from alife.spatial.cover import Cover


class DifferentHistories(unittest.TestCase):
    def setUp(self):
        self.cover = Cover(wear=0.2, closure=0.25, refill=0, rate=0.5)
        self.start = {
            "surface": torch.tensor([[[[1.0, 0.0], [1.0, 0.0]]]]),
            "own": torch.zeros(1, 2, 2),
            "recent": torch.zeros(1, 2, 2, dtype=torch.int16),
        }

    def process(
        self, fields, cells, *, restricted=False, active=(True, True), window=2
    ):
        return resolve(
            self.cover,
            **fields,
            cells=torch.tensor([cells]),
            active=torch.tensor([active]),
            restricted=restricted,
            window=window,
        )

    def test_current_work_is_always_shared(self):
        for limit in (False, True):
            fields, meal, parts = self.process(self.start, [1, 1], restricted=limit)
            torch.testing.assert_close(meal, torch.full_like(meal, 0.2))
            torch.testing.assert_close(parts["together"], torch.full_like(meal, 0.1))
            torch.testing.assert_close(parts["solo"], torch.full_like(meal, 0.1))
            self.assertFalse(parts["earlier"].any())
            self.assertFalse(parts["arriving"].any())
            self.assertAlmostEqual(fields["surface"][0, 0, 1, 0].item(), 0.6, places=6)

    def test_exchange_changes_meals_and_stock_but_preserves_public_access(self):
        prior, *_ = self.process(self.start, [0, 1])
        shared, m, p = self.process(prior, [1, 0])
        private, n, q = self.process(prior, [1, 0], restricted=True)
        self.assertTrue(
            torch.equal(shared["surface"][..., 1], private["surface"][..., 1])
        )
        self.assertTrue(p["arriving"].all())
        self.assertTrue(torch.equal(p["arriving"], q["arriving"]))
        torch.testing.assert_close(n, torch.full_like(n, 0.1))
        torch.testing.assert_close(m, torch.full_like(m, 0.175))
        torch.testing.assert_close(p["earlier"], m - n)
        self.assertFalse(p["together"].any())
        torch.testing.assert_close(
            (private["surface"] - shared["surface"])[..., 0].flatten(1), m - n
        )

    def test_recent_window_ignores_earlier_self_or_later_arrivals(self):
        prior, *_ = self.process(self.start, [0, 1])
        _, _, p = self.process(prior, [0, 1])
        self.assertFalse(p["arriving"].any())
        _, _, p = self.process(prior, [0, 0])
        self.assertFalse(p["arriving"].any())
        blank, *_ = self.process(prior, [0, 0], active=(False, False))
        expired, _, p = self.process(blank, [1, 0], active=(False, False))
        self.assertFalse(p["arriving"].any())
        self.assertTrue(self.process(blank, [1, 0])[-1]["arriving"].all())
        self.assertFalse(self.process(expired, [1, 0])[-1]["arriving"].any())

    def test_proportional_split_with_unequal_prior_access_and_scarce_stock(self):
        prior, *_ = self.process(self.start, [0, 1])
        prior["surface"][0, 0, 0, 0] = 0.095
        fields, received, p = self.process(prior, [0, 0], restricted=True)
        # Demands are .275 and .2, so the available stock covers one fifth.
        torch.testing.assert_close(received, torch.tensor([[0.055, 0.04]]))
        self.assertAlmostEqual(fields["surface"][0, 0, 0, 0].item(), 0, places=7)
        torch.testing.assert_close(p["public"], torch.tensor([[0.0475, 0.0475]]))
        self.assertFalse(p["earlier"].any())
        self.assertFalse(p["together"].any())

    def test_missing_or_unknown_access_conditions(self):
        with self.assertRaises(ValueError):
            self.process(self.start, [0, 1, 0])
        with self.assertRaises(ValueError):
            Openings(o.e.p.ARENA, o.e.p.g.GROUND, self.cover, Risks(), window=0)


class OpeningTrials(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.seed = o.SEEDS[0]
        cls.weights, targets, _ = o.e.controllers(cls.seed, o.ROOT)
        cls.hunter = targets["short"]

    def test_private_records_never_reach_either_sensor(self):
        sim = o.build(self.weights, self.hunter, "lethal", "shared", "ordinary")
        same = sim.start(2, seed=184008)
        changed = same.clone()
        changed.fields["recent"].fill_(8)
        changed.fields["own"].fill_(1.0)
        a, b = sim(same), sim(changed)
        for key, r in a.records.items():
            for name, readings in r.observations.items():
                self.assertTrue(
                    torch.equal(readings, b.records[key].observations[name])
                )
            self.assertTrue(
                torch.equal(r.actions["turn"], b.records[key].actions["turn"])
            )

    def compare(self, device):
        cfg = replace(o.DESIGN, worlds=8, seed=184008, steps=70, start=16)
        for k in ("ordinary", "scrambled", "adapted"):

            def world(plain, case=k):
                return o.build(
                    self.weights,
                    self.hunter,
                    "lethal",
                    "shared",
                    case,
                    device=device,
                    ordinary=plain,
                )

            reference = o.e.survival(world(True), cfg)
            full = o.track(world(False), cfg)
            o.compare_standard(full, reference)
            stats = o.inspect(full, cfg, "lethal", "shared")
            self.assertGreater(stats["earlier_share"], 0)
            self.assertAlmostEqual(
                stats["solo_share"] + stats["together_share"] + stats["earlier_share"],
                1.0,
                places=6,
            )
            full["arriving"][0] += 0.25
            with self.assertRaises(ValueError):
                o.inspect(full, cfg, "lethal", "shared")

    def test_exact_shared_lives(self):
        self.compare("cpu")

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA masking and pressure")
    def test_exact_shared_lives_cuda(self):
        self.compare("cuda")

    def test_archive_and_crossed_access_comparisons(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            cfg = replace(o.DESIGN, worlds=3, steps=4, start=2, window=2)
            opts = {"seeds": [self.seed], "design": cfg}
            rows = o.study(root, **opts)
            self.assertEqual(rows, o.study(root, **opts, audit=True))
            self.assertEqual(rows, o.study(root, **opts, reproduce=True))
            report = o.summarize(dict.fromkeys(o.SEEDS, rows[self.seed]), repeats=4)
            self.assertEqual(report["intervals"]["units"], 7)
            v = report["means"]
            self.assertEqual(
                v["lethal.interaction.motion.ticks"],
                v["lethal.shared.motion.ticks"] - v["lethal.restricted.motion.ticks"],
            )
            with self.assertRaises(ValueError):
                o.study(root, **opts, audit=True, window=3)
