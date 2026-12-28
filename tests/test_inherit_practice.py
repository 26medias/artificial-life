import unittest
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch

from alife.analysis.parenthood import debit_effect
from alife.experiments import plasticity as p
from alife.habitats.brood import Brood

SMALL = Brood(founders=4, slots=7, mature=1, youngest=12, oldest=20, threshold=8)
DESIGN = p.b.Design(6, 193000, (8, 16, 24))


class Receipts(unittest.TestCase):
    @torch.inference_mode()
    def test_update_difference_agrees_with_direct_logit_comparison(self):
        ctrl = p.b.h.create("immediate", 193000)
        life = replace(SMALL, founders=1, slots=2)
        sim = p.b.engine(ctrl, "anchor", life, debug=True)
        state = sim.start(10, seed=193000)
        pop = state.groups[p.b.GROUP]
        pop.genes["plasticity"][:, 0] = 0.5
        pop.body["paid"][:, 0] = True
        pop.body["energy"][:, 0] = 5.0
        pop.body["integrity"][:, 0] = 5.0
        pop.memory["commands"][:, 0, 0] = 1
        pop.memory["score"][:, 0, 0] = 0.5
        pop.memory["measurement"][:, 0] = 18.0
        record = sim(state).records[p.b.GROUP]
        controller = sim.groups[p.b.GROUP].controller
        reserves = sim.habitat.meal.stores
        diff = debit_effect(controller, pop, record, 5, reserves)
        expected = torch.zeros_like(record.signals["motor_bias"])
        expected[:, 0, 1] = 0.4
        alt = ctrl.step(record.observations, pop.memory, motor_bias=expected)
        delta = record.signals["probability"][:, 0] - alt.signals["probability"][:, 0]
        self.assertTrue(diff[:, :2].eq(1).all())
        self.assertFalse(diff[:, 2].any())
        torch.testing.assert_close(diff[:, 3], delta[:, 1].double(), atol=2e-7, rtol=0)
        torch.testing.assert_close(
            diff[:, 4], delta.abs().sum(-1).double() * 0.5, atol=2e-7, rtol=0
        )
        self.assertTrue(diff[:, 3].lt(0).all())
        before = pop.memory["measurement"].clone()
        pop.body["paid"].zero_()
        self.assertFalse(debit_effect(controller, pop, record, 5, reserves).any())
        self.assertTrue(torch.equal(before, pop.memory["measurement"]))


class Lifetimes(unittest.TestCase):
    def setUp(self):
        self.ctrl = p.b.h.create("immediate", 193000)

    def sample(self, express=True, device="cpu", capture=0):
        sim = p.b.engine(self.ctrl, "anchor", SMALL, express=express, regrowth=0.30).to(
            device
        )
        return p.run(sim, 193000, DESIGN, block=8, capture=capture)

    def test_genetic_identity_treats_extinct_worlds_as_last_occupied(self):
        row = self.sample()
        summary = p.inspect(row, True, DESIGN, SMALL)
        self.assertGreater(float(summary["births"][-1]), 0)
        self.assertGreater(float(summary["fraction_adapted"][-1]), 0)
        self.assertTrue(
            torch.allclose(
                summary["last_plasticity"],
                summary["selection_plasticity"] + summary["plasticity_transmission"],
            )
        )
        for key in (
            "marker_death",
            "plasticity_transmission",
            "out_tissue",
            "births",
            "receipts",
            "variation",
            "spread_plasticity",
            "decisions",
            "stock",
            "last",
        ):
            bad = deepcopy(row)
            if key == "last":
                bad["endpoint"].append([0, 0])
            else:
                bad["history"][key][-1][0] += 50000.0
            with self.subTest(key=key), self.assertRaises(ValueError):
                p.inspect(bad, True, DESIGN, SMALL)

    def test_silencing_disables_reinforcement_even_after_mutation(self):
        row = self.sample(False)
        report = p.inspect(row, False, DESIGN, SMALL)
        self.assertFalse(report["adapted"].any())
        self.assertFalse(report["variation"].any())
        self.assertGreater(float(report["spread_plasticity"].max()), 0)
        with self.assertRaises(ValueError):
            p.inspect(self.sample(True), False, DESIGN, SMALL)

    def test_empty_endpoints_and_zero_receipts(self):
        life = replace(SMALL, initial=1, youngest=2, oldest=2, threshold=12)
        sim = p.b.engine(self.ctrl, "stride", life)
        row = p.run(sim, 193000, DESIGN, block=8)
        report = p.inspect(row, True, DESIGN, life)
        self.assertIsNone(report["last_if_occupied"])
        self.assertTrue(report["last_if_extinct"].eq(0).all())
        self.assertIsNone(report["variation_rate"])
        self.assertEqual(row["endpoint"], [])

    def test_pairing_audit_and_independent_runs(self):
        with (
            TemporaryDirectory() as folder,
            patch.object(p.b.h, "read", return_value=self.ctrl),
        ):
            path = Path(folder)
            seed = p.SEEDS[-1]
            for mode in p.b.MODES:
                p.save(path / f"{mode}-{seed}.json.gz", {"mode": mode})
            kwargs = {
                "extra": path,
                "out": path / "trial",
                "seeds": [seed],
                "life": SMALL,
                "design": replace(DESIGN, ticks=(8,)),
                "block": 8,
            }
            result = p.study(**kwargs)
            p.study(**kwargs, audit=True)
            p.study(**kwargs, arms=p.ARMS[:2], reproduce=True)
            stats = p.summarize(
                dict.fromkeys(p.SEEDS, result[seed]), kwargs["design"], repeats=8
            )
            self.assertEqual(stats["units"], 12)
            self.assertEqual(
                stats["estimates"][p.PRIMARY]["mean"], result[seed][p.PRIMARY].tolist()
            )
            p.save(path / f"immediate-{seed}.json.gz", {"other": seed})
            with self.assertRaises(ValueError):
                p.study(**kwargs, audit=True)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA selection history")
    def test_cuda_capture_retains_the_population_and_counterfactual(self):
        a = self.sample(device="cuda")
        b = self.sample(device="cuda", capture=4)
        self.assertEqual(a, b)
        p.inspect(a, True, DESIGN, SMALL)
