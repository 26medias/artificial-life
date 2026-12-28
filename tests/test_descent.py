import tempfile
import unittest
from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import torch

from alife.experiments import descent as d


class UninterruptedDescent(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.design = d.t.s.Design(5, 183016, (4, 8, 12, 16))
        cls.life = replace(
            d.t.s.LIFE,
            founders=6,
            capacity=10,
            mature=2,
            age_min=14,
            age_max=18,
            birth_at=1.35,
            transfer=1.1,
        )
        cls.options = {"design": cls.design, "life": cls.life, "block": 4}
        cls.seed = d.SEEDS[0]
        cls.hunter = d.t.p.opponent(cls.seed)

    def test_rounding_at_full_stock_is_not_unaccounted_food(self):
        sim = d.treatment(self.hunter, "mutable", life=self.life)
        start = sim.start(1, seed=self.design.seed)
        stock = start.fields["surface"][..., 0]
        stock.fill_(0.9999926090240479)
        measured = d.measure(sim)(start, sim(start))[0]
        flows = dict(zip(d.FLOWS, measured[len(d.COUNTS) : -1], strict=True))
        self.assertEqual(float(flows["renewed"]), 0)
        self.assertGreater(float(flows["nominal"]), 0)
        self.assertLess(float(flows["nominal"]), stock.numel() * 2**-25)

    def test_simulation_matches_calibration_exactly(self):
        for key in ("mutable", "masked", "harmless"):
            sim = d.treatment(self.hunter, key, life=self.life)
            start = sim.start(self.design.worlds, seed=self.design.seed)
            data = d.run(sim, start, self.design, block=4)
            pilot = d.t.calibration(sim, self.design, block=4)
            self.assertEqual(data["history"]["births"], pilot["births"])
            self.assertEqual(data["history"]["size"], pilot["size"])
            original = start.groups[d.GROUP].genes["steering"][:, : self.life.founders]
            row = d.inspect(data, original, key, design=self.design, life=self.life)
            self.assertGreater(row["births"][-1], 0)
            self.assertLess(max(row["energy_error"]), 0.0001)
            self.assertLess(max(row["stock_error"]), 0.0001)
            self.assertGreater(row["different_weights"], 0)
            if key == "harmless":
                self.assertEqual(row["captured"][-1], 0)

    def test_extinct_world_keeps_its_zero_census_and_endpoint(self):
        ground = replace(d.GROUND, cost=3.0)
        with tempfile.TemporaryDirectory() as root:
            founders, data, stats = d.trial(
                self.seed, "standing", Path(root), ground=ground, **self.options
            )
            self.assertEqual(stats["active"], [0] * 4)
            self.assertIsNone(stats["different_weights"])
            self.assertEqual(data["steering"], [])
            families, w = d.cohort(data, self.design, self.life)
            self.assertFalse(w.any())
            self.assertTrue(families.eq(-1).all())
            data["history"]["decisions"][-1][0] += 1
            with self.assertRaises(ValueError):
                d.inspect(
                    data,
                    founders,
                    "standing",
                    design=self.design,
                    life=self.life,
                    ground=ground,
                )

    def test_standing_founders_and_endpoint_identity(self):
        with tempfile.TemporaryDirectory() as root:
            saved = d.trial(self.seed, "standing", Path(root), **self.options)
            founders, data, stats = saved
            self.assertEqual(stats["different_weights"], 0)
            family, w = d.cohort(data, self.design, self.life)
            active = family >= 0
            index = torch.arange(self.design.worlds)[:, None].expand_as(family)
            self.assertTrue(
                torch.equal(w[active], founders[index[active], family[active]])
            )
            changed = deepcopy(data)
            changed["steering"][0][1] += 0.01
            with self.assertRaises(ValueError):
                d.inspect(
                    changed, founders, "standing", design=self.design, life=self.life
                )
            for key in ("deaths", "stock", "received", "generation", "largest"):
                changed = deepcopy(data)
                changed["history"][key][-1][0] += 100
                with self.assertRaises(ValueError):
                    d.inspect(
                        changed,
                        founders,
                        "standing",
                        design=self.design,
                        life=self.life,
                    )

    def test_all_arms_share_founders_and_keep_distinct_laws(self):
        with tempfile.TemporaryDirectory() as root:
            root = Path(root)
            rows = d.study(root, seeds=[self.seed], **self.options)
            self.assertEqual(len(list(root.glob("founders-*"))), 1)
            by_arm = rows[self.seed]
            self.assertEqual(by_arm["standing"]["different_weights"], 0)
            self.assertGreater(
                by_arm["redraw"]["different_weights"],
                by_arm["mutable"]["different_weights"],
            )
            again = d.study(root, seeds=[self.seed], reproduce=True, **self.options)
            self.assertEqual(rows, again)
            summary = d.summarize(
                dict.fromkeys(d.SEEDS, by_arm), self.design, repeats=32
            )
            self.assertEqual(summary["intervals"]["units"], 7)
            path = root / f"founders-{self.seed}.json.gz"
            record = d.load(path)
            record["steering"][0][0][0] += 0.001
            d.save(path, record)
            with self.assertRaises(ValueError):
                d.study(root, seeds=[self.seed], audit=True, **self.options)
            with self.assertRaises(ValueError):
                d.trial(self.seed, "mutable", root, **self.options)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA descent")
    @torch.inference_mode()
    def test_graph_preserves_census_and_steering_through_slot_reuse(self):
        sim = d.treatment(self.hunter, "mutable", device="cuda", life=self.life)
        start = sim.start(self.design.worlds, seed=self.design.seed)
        eager = d.run(sim, start, self.design, block=4)
        self.assertEqual(eager, d.run(sim, start, self.design, block=4, capture=4))
