import unittest
from copy import deepcopy

import torch

from alife.core import Layout
from alife.experiments import observation as experiment
from alife.experiments import observe_trials as probe
from alife.experiments.evaluate_observation import summarize
from alife.habitats.shared_patch import RESIDENT, VISITOR, Patch, observe, ports
from alife.learning.observation import batch, expose, meals


class TrialTests(unittest.TestCase):
    def setUp(self):
        self.layout = Layout(21, 1, torch.device("cpu"))
        self.cfg = Patch(access=4, meals=3)
        self.visitor = experiment.create("field", 13, self.cfg, "cpu")
        self.resident = experiment.resident(experiment.ROOT, 401, "cpu")[0]

    @torch.inference_mode()
    def test_masked_visitors_cannot_tell_who_ate_or_what_helped(self):
        c = self.cfg
        trial, draws = batch(c, self.layout, 317, "test")
        args = (c, trial, draws, self.resident, self.visitor)
        normal = expose(*args, visibility="blank")
        for params in ({"reverse": True}, {"random": True}):
            v = expose(*args, visibility="blank", **params)
            self.assertFalse(v.choices.eq(normal.choices).all())
            torch.testing.assert_close(normal.memory, v.memory, atol=0, rtol=0)
            a = meals(c, trial, draws, self.visitor, normal.memory)
            b = meals(c, trial, draws, self.visitor, v.memory)
            torch.testing.assert_close(a, b, atol=0, rtol=0)
        intact = expose(*args)
        self.assertTrue((normal.memory["field"] != intact.memory["field"]).any())
        other = probe.transplant(normal.memory, intact.memory, "swap_other")
        self.assertIs(other["field"], normal.memory["field"])
        self.assertIs(other["pool"], intact.memory["pool"])
        back = probe.transplant(other, intact.memory, "swap_field")
        torch.testing.assert_close(back, intact.memory)

    @torch.inference_mode()
    def test_removing_extra_frames_preserves_all_other_readings_and_draws(self):
        long = Patch(wait=7)
        f, d = batch(long, self.layout, 113, "extended")
        cut, g, e = probe.shorten(long, f, d)
        h = self.layout.zeros(2)
        for t in range(cut.steps):
            original = t if t < cut.opening else t + long.wait
            torch.testing.assert_close(e[t], d[original], atol=0, rtol=0)
            for key in (RESIDENT, VISITOR):
                torch.testing.assert_close(
                    observe(cut, g.fields, t, key, h),
                    observe(long, f.fields, original, key, h),
                )
                torch.testing.assert_close(
                    ports(g.fields, t, key), ports(f.fields, original, key)
                )
        with self.assertRaises(ValueError):
            probe.shorten(cut, g, e)

    @torch.inference_mode()
    def test_comparator_uses_visual_appearance_after_reordering(self):
        c = Patch(access=1, noise=0)
        f, d = batch(c, self.layout, 221, "single")
        seen = expose(c, f, d, self.resident, self.visitor)
        r = probe.demonstrate(c, f, seen)
        self.assertEqual([x[0] for x in r["picked"]], r["rule"])

    def test_audit_rejects_missing_or_impossible_measurements(self):
        c = self.cfg
        residents = (self.resident, self.resident)
        visitors = {k: experiment.create(k, 9, c, "cpu") for k in experiment.METHODS}
        methods = tuple(visitors)
        data = {}
        for wide, label in ((True, "six"), (False, "main")):
            x = probe.compare(c, self.layout, 31, residents, visitors, wide=wide)
            data[label] = probe.check(c, x, self.layout.worlds, methods, wide=wide)
            for corrupt in ("missing", "action", "balance", "probability"):
                bad = deepcopy(x)
                if corrupt == "missing":
                    del bad["actors"]["field"]["blank"]
                if corrupt == "action":
                    bad["actors"]["field"]["full"]["picked"][0][1] = 7
                if corrupt == "balance":
                    bad["rich"][0][0] = not bad["rich"][0][0]
                if corrupt == "probability":
                    bad["actors"]["hybrid"]["full"]["probability"][0] = float("nan")
                with self.assertRaises(ValueError):
                    probe.check(c, bad, self.layout.worlds, methods, wide=wide)
        report = summarize([data], [123])
        field = report["means"]["main"]["actors"]["field"]
        effect = report["effects"]["main"]["field"]["full_minus_blank"]
        self.assertAlmostEqual(
            effect["mean"], field["full"]["first"] - field["blank"]["first"]
        )
        self.assertEqual(field["full"], field["alternate"])
