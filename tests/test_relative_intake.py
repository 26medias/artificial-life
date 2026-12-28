import tempfile
import unittest
from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import torch

from alife.core import Layout, RandomStream
from alife.experiments import relative_intake as r
from alife.neural.calibration import RelativeFeedback
from alife.neural.choices import SampleValues

EVO = replace(r.p.DEFAULT, worlds=2, population=8, interval=1, generations=1)
COURSE = r.m.Design(batch=16, duration=2)
LAYOUT = Layout(2, 2, torch.device("cpu"))


class Calibration(unittest.TestCase):
    def run_rule(self, gains, freeze):
        rule = RelativeFeedback(SampleValues(), window=2, freeze=freeze)
        state = {**rule.initial(LAYOUT, 2), "index": LAYOUT.zeros(dtype=torch.long)}
        for value in (999, 0, -2, 3, 0):
            choice, memory, signals = rule(state, gains * value, LAYOUT.full(0.625))
            state = {**memory, "index": choice}
            yield state, signals

    def test_individual_units_cancel_even_after_zero_and_negative_feedback(self):
        gains = torch.tensor([[1.0, 4.0], [0.25, 0.5]])
        for freeze in (True, False):
            a = list(self.run_rule(gains, freeze))
            b = list(self.run_rule(torch.ones_like(gains), freeze))
            refs = (0, 0, 1, 1, 1) if freeze else (0, 0, 1, 2, 1)
            values = (0, 0, -2, 3 if freeze else 1.5, 0)
            for i, ((x, p), (y, q)) in enumerate(zip(a, b, strict=True)):
                self.assertTrue(torch.equal(x["reference"], gains * refs[i]))
                self.assertTrue(x["samples"].eq(min(i, 2)).all())
                self.assertTrue(p["relative"].eq(values[i]).all())
                self.assertTrue(torch.equal(p["relative"], q["relative"]))
                for k in x.keys() - {"reference"}:
                    self.assertTrue(torch.equal(x[k], y[k]))
        with self.assertRaises(ValueError):
            RelativeFeedback(SampleValues(), window=0)

    def test_frozen_zero_reference_stays_finite(self):
        rule = RelativeFeedback(SampleValues(), window=1, freeze=True)
        state = rule.initial(LAYOUT, 2)
        for reading in (9.0, 0.0, 4.0):
            private = {**state, "index": LAYOUT.zeros(dtype=torch.long)}
            _, state, info = rule(private, LAYOUT.full(reading), LAYOUT.full(0.5))
            self.assertFalse(info["relative"].any())
            self.assertTrue(state["actor"].isfinite().all())

    def test_gain_starts_on_meal_33_without_reaching_the_rule_early(self):
        config = r.Calibrated(arm="early_up")
        rule, law = config.parts()
        genes = law.founders(LAYOUT, RandomStream(185003, "cpu"))
        state = rule.initial(LAYOUT, 2)
        self.assertNotIn("completed", rule.rule.initial(LAYOUT, 2))
        for t in range(35):
            private = {**state, "index": LAYOUT.zeros(dtype=torch.long)}
            _, state, info = rule(private, LAYOUT.full(1.0), LAYOUT.full(0.2), genes)
            self.assertTrue(state["completed"].eq(t).all())
            self.assertTrue(
                info["relative"].eq(0 if t == 0 else (1 if t <= 32 else 4)).all()
            )
            self.assertTrue(state["samples"].eq(min(8, t)).all())


class Bodies(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.motors = torch.stack([r.m.b.bank(s) for s in r.m.b.a.SEEDS])
        cls.genes = EVO.parts()[1].founders(
            Layout(16, 1, torch.device("cpu")), RandomStream(185011, "cpu")
        )
        cls.options = {"design": COURSE, "evo": EVO, "lives": 1}

    def observe(self, body, arm, device="cpu", capture=0):
        return r.simulate(
            body,
            arm,
            185012,
            self.genes,
            self.motors,
            device=device,
            capture=capture,
            **self.options,
        )

    def check_equivalence(self, device, capture):
        for body in r.TEST:
            observed = {}
            for rule in ("recent", "early"):
                reference = self.observe(body, rule, device, capture)
                observed[rule] = reference["prefixes"]
                r.inspect(reference, body, **self.options)
                for suffix in ("_quarter", "_four"):
                    result = self.observe(body, rule + suffix, device, capture)
                    self.assertEqual(reference, result)
            r.verify(observed)

    def test_constant_gain_cancels_in_both_bodies(self):
        self.check_equivalence("cpu", 0)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_captured_simulations_unchanged_under_scaling(self):
        self.check_equivalence("cuda", 2)
        for body in r.TEST:
            self.assertEqual(
                self.observe(body, "recent_up", "cuda"),
                self.observe(body, "recent_up", "cuda", 2),
            )

    def test_individual_paths_match_before_readings_change(self):
        for body in r.TEST:
            data = self.observe(body, "raw")
            checks = {"raw": data["prefixes"]}
            for arm in ("raw_up", "raw_down"):
                checks[arm] = self.observe(body, arm)["prefixes"]
            r.verify(checks)
            changed = deepcopy(checks)
            changed["raw_down"]["33"] = "1" * 64
            with self.assertRaises(ValueError):
                r.verify(changed)
            self.assertEqual(
                self.observe(body, "raw")["outcomes"],
                self.original(body),
            )

    def original(self, body):
        if body == "mobile":
            return r.m.evaluate("rise", 185012, self.motors, self.genes, COURSE, EVO)
        weights = {k: v.squeeze(1).unflatten(0, (2, 8)) for k, v in self.genes.items()}
        return r.ep.evaluate(*r.ep.setup(EVO, 184012, "cpu", 0), weights, 1)

    def test_symmetric_change_contrast_is_paired_at_population_level(self):
        rows = {}
        for s in r.SEEDS:
            rows[s] = {}
            for arm in r.ARMS:
                amount = 10 if arm.startswith("recent") else 3
                if arm == "recent_down":
                    amount = 18
                rows[s][arm] = {"value": torch.full((2, 1), float(amount))}
        result = r.summarize(rows, repeats=12)
        self.assertEqual(result["units"], 8)
        self.assertEqual(result["blocks"]["recent-early_shift.value"], [11] * 4)
        self.assertEqual(result["estimates"]["recent-early_change.value"]["mean"], [4])
        del rows[r.SEEDS[0]]["recent"]
        with self.assertRaises(ValueError):
            r.summarize(rows, repeats=12)

    def test_archive_uses_the_original_newborn_weights(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            r.p.study(root, seeds=r.SEEDS[:1], design=EVO)
            config = {
                **self.options,
                "root": root,
                "out": root / "result",
                "seeds": r.SEEDS[:1],
                "arms": ["recent_up"],
            }
            r.study("filter", **config)
            r.study("filter", **config, audit=True)
            r.study("filter", **config, reproduce=True)
            with self.assertRaises(ValueError):
                r.study("filter", **{**config, "lives": 2}, audit=True)
