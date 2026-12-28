import unittest
from dataclasses import replace

import torch

from alife.core import Layout
from alife.experiments import roaming as r
from alife.neural.motor_history import HistoryRule, MotorHistory, Practice
from alife.neural.sites import at_site
from alife.spatial import Box, Grid, sphere


class Adaptation(unittest.TestCase):
    def setUp(self):
        self.layer = MotorHistory()
        self.layout = Layout(2, 3, torch.device("cpu"))

    def test_private_score_equals_autograd_including_wait_and_repeated_actions(self):
        for n in (1, 2, 5, 8):
            x = self.layer.initial(self.layout)
            x["commands"] = torch.tensor([0, n - 1, 0]).expand_as(x["commands"])
            x["sensitivity"] = torch.randn(
                2, 3, 3, generator=torch.Generator().manual_seed(52), requires_grad=True
            )
            bias, features, updated = self.layer.adapt(x, torch.zeros(2, 3), n)
            prior = torch.arange(n).float()
            logp = (prior + bias).log_softmax(-1)
            act = torch.arange(6).reshape(2, 3) % n
            y = self.layer.remember(x, updated, features, logp.exp(), act)
            grad = torch.autograd.grad(
                logp.gather(-1, act[..., None]).sum(), x["sensitivity"]
            )[0]
            torch.testing.assert_close(y["score"], grad)
            self.assertTrue(torch.equal(y["commands"][..., 0], act))

    def test_credit_uses_only_the_previous_measured_change_in_the_same_body(self):
        state = self.layer.initial(self.layout)
        z = torch.zeros(2, 3)
        p = torch.full((2, 3, 2), 0.5)
        a = torch.zeros_like(z, dtype=torch.long)
        for measure in (z + 100, z + 100):
            b, f, u = self.layer.adapt(state, measure, 2)
            self.assertFalse(b.any())
            state = self.layer.remember(state, u, f, p, a)
        reading = z + 100
        reading[0, 0] = 101
        b, _, u = self.layer.adapt(state, reading, 2)
        self.assertAlmostEqual(float(b[0, 0, 0]), 0.4)
        self.assertEqual(int(torch.count_nonzero(b)), 1)
        self.assertEqual(u["baseline"][0, 0], 0.1)
        b, _, _ = self.layer.adapt(state, reading, 2, late=True)
        self.assertFalse(b.any())
        b, _, _ = self.layer.adapt(state, reading, 2, gain=z)
        self.assertFalse(b.any())
        _, _, u = self.layer.adapt(state, z + 1e5, 2)
        self.assertTrue(u["sensitivity"].norm(dim=-1).le(8.00001).all())
        self.assertFalse(self.layer.initial(self.layout)["sensitivity"].any())

    def test_malformed_parameters(self):
        for rule in (
            {"depth": 0},
            {"baseline": 2},
            {"bound": 0.0},
            {"step": float("nan")},
        ):
            with self.assertRaises(ValueError):
                HistoryRule(**rule)
        with self.assertRaises(ValueError):
            self.layer.adapt(self.layer.initial(self.layout), torch.zeros(2), 5)


class Readout(unittest.TestCase):
    def setUp(self):
        self.base = r.h.create("immediate", 192001)
        self.opts = {"anchored": True, "debug": True}

    @torch.inference_mode()
    def test_frozen_motors_reproduce_an_unmodified_controller(self):
        sims = [
            r.r.build(brain, **self.opts)
            for brain in (self.base, Practice(self.base, (12.0, 12.0), learn=False))
        ]
        states = [s.start(32, seed=192001) for s in sims]
        for _ in range(14):
            a, b = (s(state) for s, state in zip(sims, states, strict=True))
            self.assertTrue(
                torch.equal(
                    a.records["bodies"].actions["intake"],
                    b.records["bodies"].actions["intake"],
                )
            )
            vals = b.state.groups["bodies"].memory
            for key, value in a.state.groups["bodies"].memory.items():
                self.assertTrue(torch.equal(value, vals[key]), key)
            self.assertFalse(vals["sensitivity"].any())
            states = [a.state, b.state]

    @torch.inference_mode()
    def test_selected_motor_supplies_the_record_in_3d(self):
        model = Practice(self.base, (12.0, 12.0))
        opts = {
            "grid": Grid(Box((8.0,) * 3, True), (8,) * 3),
            "offsets": 1.2 * sphere(7),
        }
        sim = r.r.build(model, **opts, **self.opts)
        state = sim.start(48, seed=192001)
        for t in range(6):
            step = sim(state)
            rec = step.records["bodies"]
            cmd = rec.actions["intake"]
            pop = step.state.groups["bodies"]
            self.assertTrue(
                torch.equal(pop.memory["commands"][pop.alive][:, 0], cmd[pop.alive])
            )
            z = self.base.codec.encode(rec.observations["sites"])
            selected = (cmd > 0) & pop.alive
            self.assertTrue(
                torch.equal(
                    pop.memory["previous"][selected],
                    at_site(z, (cmd - 1).clamp_min(0))[selected],
                )
            )
            if t < 2:
                self.assertFalse(rec.signals["motor_bias"].any())
            state = step.state
        self.assertTrue(pop.memory["sensitivity"].any())
        design = replace(r.DEFAULT, worlds=48, steps=12, batches=1, first=192001)
        rec = r.sample(sim, "limited_anchor", "immediate", design.first, design)
        r.sample(sim, "limited_anchor", "immediate", design.first, design, saved=rec)
        with self.assertRaises(ValueError):
            r.decode(rec["commands"], design, "limited_anchor")

    def test_defensive_shapes(self):
        with self.assertRaises(ValueError):
            Practice(self.base, (12.0,))
        state = r.r.build(self.base).start(4, seed=192001)
        pop = state.groups["bodies"]
        with self.assertRaises(ValueError):
            self.base.step(
                {
                    "sites": torch.ones(4, 1, 4, 6),
                    "feedback": torch.zeros(4, 1, 2),
                    "internal": torch.zeros(4, 1, 2),
                },
                pop.memory,
                motor_bias=torch.zeros(4, 1, 4),
            )
