import tempfile
import unittest
from copy import deepcopy
from pathlib import Path

import torch

from alife.core import Layout
from alife.experiments import evaluate_transfer_choice as x


def small():
    return x.Design(
        20,
        6,
        x.e.Course(
            worlds=12,
            pre=3,
            post=4,
            window=2,
            probe=1,
            settings=x.e.b.Settings(duration=2),
        ),
    )


class FeedTransfer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = small()
        cls.rules = {k: x.t.create(178041, k) for k in x.t.MODES}
        for net in cls.rules.values():
            with torch.no_grad():
                net.score.weight.fill_(0.75)
        cls.bank = x.e.b.bank(x.e.b.a.SEEDS[0])
        cls.flow = x.stationary(cls.rules, 178042, cls.cfg)
        cls.moving = x.mobile(cls.rules, cls.bank, 178043, cls.cfg)

    def test_shared_control_intake_and_unchanged_weights(self):
        row = x.inspect(self.flow, self.moving, self.cfg)
        m = row["metrics"]
        for net in self.rules.values():
            self.assertTrue((net.score.weight == 0.75).all())
        for name, flow in x.FLOWS.items():
            self.assertAlmostEqual(m[name + ".chance.match"], 1 / flow.bands, places=6)
            for k in x.RULES:
                self.assertLessEqual(m[f"{name}.{k}.food"], m[f"{name}.pool.ceiling"])
        runs = x.e.Assay(self.cfg.course).evaluate(self.bank, 178043)["paths"]
        for first in x.e.TYPES:
            for key in ("private", "chance", "smooth", "rough"):
                before = "pre" if key == "private" else key + "_pre"
                after = "switch" if key == "private" else key
                original = torch.tensor(
                    runs[first][before]["trajectory"] + runs[first][after]["trajectory"]
                )
                current = torch.tensor(self.moving[first][key]["trajectory"])
                torch.testing.assert_close(
                    current[:, :2], original[:, :2], rtol=0, atol=0
                )
                torch.testing.assert_close(
                    current[:, 2], original[:, 2] * self.cfg.course.settings.duration
                )

    def test_constant_intervention_preserves_memory_of_choices(self):
        rule = x.UniformMeal(self.rules["pool"])
        layout = Layout(3, 2, torch.device("cpu"))
        memory = rule.initial(layout, 2)
        for _ in range(5):
            state = {**memory, "index": layout.zeros(dtype=torch.long)}
            draw = layout.full(0.2)
            a, memory, signals = rule(state, layout.full(0.5), draw)
            b, other, _ = rule(state, layout.full(3.0), draw)
            self.assertTrue(torch.equal(a, b))
            for k, v in other.items():
                self.assertTrue(torch.equal(v, memory[k]))
        self.assertTrue(signals["levels"].any())
        self.assertTrue(memory["choice.history"][..., 0, 0].any())

    def test_mismatched_controls_and_aggregate_rejected(self):
        for k in ("condition", "ceiling", "excess", "missing"):
            flow, mob = deepcopy(self.flow), deepcopy(self.moving)
            if k == "condition":
                del flow["five"]["pool"]
            elif k == "ceiling":
                flow["stable"]["direct"]["lives"][0][3] += 0.001
            elif k == "excess":
                mob["rough"]["pool"]["trajectory"][1][1] = 1.5
            else:
                del mob["smooth"]["values"]
            with self.assertRaises(ValueError):
                x.inspect(flow, mob, self.cfg)

    def test_archive_reproduction(self):
        fit = x.t.Fit(worlds=8, steps=3, batches=2)
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            seeds = x.t.SEEDS[:1]
            x.t.study(root, fit=fit, seeds=seeds)
            kw = {
                "root": root,
                "out": root,
                "seeds": seeds,
                "fit": fit,
                "cfg": x.Design(
                    4,
                    2,
                    x.e.Course(
                        worlds=4,
                        pre=1,
                        post=1,
                        probe=1,
                        window=1,
                        settings=x.e.b.Settings(duration=1),
                    ),
                ),
            }
            data = x.study(**kw)
            self.assertEqual(data, x.study(**kw, audit=True))
            self.assertEqual(data, x.study(**kw, reproduce=True))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA transfer comparison")
    def test_mobile_capture(self):
        cfg = small()
        a = x.mobile(self.rules, self.bank, 178044, cfg, "cuda")
        b = x.mobile(self.rules, self.bank, 178044, cfg, "cuda", capture=2)
        self.assertEqual(a, b)
        x.inspect(x.stationary(self.rules, 178045, cfg, "cuda"), b, cfg)
