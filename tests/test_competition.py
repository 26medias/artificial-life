import unittest
from copy import deepcopy
from dataclasses import replace

import torch

from alife.core import Controller, Decision, Layout, RandomStream
from alife.experiments import competition as c
from alife.experiments import escape
from alife.neural.variants import InheritedPair


class Dummy(Controller):
    def __init__(self, value):
        super().__init__()
        self.value = value

    def initial(self, layout, genes):
        if "variant" in genes:
            raise ValueError("A controller saw the selector")
        return {"state": layout.full(self.value, 2)}

    def forward(self, observations, memory, genes, rng):
        if "variant" in genes:
            raise ValueError("A controller saw the selector")
        private = memory["state"] + self.value
        noise = rng.uniform(*private.shape[:2])
        return Decision(
            {"choice": private[..., 0] + noise}, {"state": private}, {"draw": noise}
        )


class Inheritance(unittest.TestCase):
    def test_local_selection_uses_common_draws_and_preserves_each_memory(self):
        layout = Layout(5, 8, torch.device("cpu"))
        genes = c.Clones(8).founders(layout, RandomStream(449, "cpu"))
        self.assertTrue(genes["variant"].sum(1).eq(4).all())
        mix = InheritedPair(Dummy(2), Dummy(-1))
        private = mix.initial(layout, genes)
        start = torch.where(genes["variant"], 2.0, -1.0)
        for tick in range(3):
            before = private["state"].clone()
            seed = 450 + tick
            decision = mix({}, private, genes, RandomStream(seed, "cpu"))
            self.assertTrue(torch.equal(before, private["state"]))
            expected = RandomStream(seed, "cpu").fork("action").uniform(*layout.shape)
            torch.testing.assert_close(decision.signals["draw"], expected)
            torch.testing.assert_close(
                decision.actions["choice"], (2 + tick) * start + expected
            )
            private = decision.memory
        with self.assertRaises(ValueError):
            mix.initial(layout, {"variant": layout.zeros()})
        with self.assertRaises(ValueError):
            mix.combine(genes["variant"], private, {})
        with self.assertRaises(ValueError):
            mix.combine(genes["variant"], private, {"state": layout.zeros(1)})


class Competition(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.policies = {
            mode: escape.create(escape.SEEDS[0], mode) for mode in escape.MODES
        }
        cls.design = c.Design(worlds=3, population=c.Population(4, 6), schedule=(2, 7))
        life = replace(c.BASE.life, mature=1, birth_at=1.5, transfer=0.5, lifespan=5)
        cls.cfg = replace(c.BASE, life=life, surfaces=3)

    def make(self, kind, *, debug=True):
        return c.assemble(
            self.policies, self.cfg, kind, self.design.population, debug=debug
        )

    @torch.inference_mode()
    def test_label_exchange_keeps_every_physical_initial_condition(self):
        a = self.make("mixed")
        b = self.make("complement")
        x = a.start(3, seed=194)
        y = b.start(3, seed=194)
        torch.testing.assert_close(x.fields, y.fields)
        r, s = x.groups["residents"], y.groups["residents"]
        torch.testing.assert_close(r.body, s.body)
        torch.testing.assert_close(r.memory, s.memory)
        self.assertTrue(torch.equal(r.genes["variant"] ^ s.genes["variant"], r.alive))
        m, n = a(x), b(y)
        left, right = m.records["residents"], n.records["residents"]
        self.assertEqual(
            set(left.observations),
            {"spectrum", "last_touch", "feedback", "velocity", "fatigue"},
        )
        torch.testing.assert_close(left.observations, right.observations)
        self.assertTrue(left.newborn.any())
        born = m.state.groups["residents"]
        for value in born.memory.values():
            self.assertFalse(value[left.newborn].any())

    @torch.inference_mode()
    def test_neutral_selector_cannot_change_trajectories(self):
        a = self.make("history")
        b = self.make("history")
        b.groups["residents"].genome.complement = True
        x, y = a.start(3, seed=197), b.start(3, seed=197)
        for _ in range(9):
            x, y = a(x).state, b(y).state
            torch.testing.assert_close(x.fields, y.fields, atol=0, rtol=0)
            p, q = x.groups["residents"], y.groups["residents"]
            self.assertTrue(
                torch.equal(p.genes["variant"] ^ q.genes["variant"], p.alive)
            )
            torch.testing.assert_close(p.uid, q.uid)
            torch.testing.assert_close(p.body, q.body, atol=0, rtol=0)
            torch.testing.assert_close(p.memory, q.memory, atol=0, rtol=0)

    def test_measurements_preserve_lineage_balances_and_catch_tampering(self):
        rows = {
            name: c.measure(self.make(kind), 199, self.design)
            for name, (kind, _) in c.trials(self.design).items()
        }
        # The identical habitat copies check the price contrast independently.
        fit = c.combine(rows, self.design)
        report = c.summarize([fit, fit])
        self.assertEqual(report["contrasts"]["estimates"]["price"]["mean"], [0, 0])
        self.assertEqual(self.policies["history"].intervention, "intact")
        broken = deepcopy(rows["mixed"])
        broken["size"][-1][0][0] += 1
        with self.assertRaises(ValueError):
            c.inspect(broken, self.design)
        broken = deepcopy(rows["mixed"])
        broken["lost"][-1][0][1] += 0.02
        with self.assertRaises(ValueError):
            c.inspect(broken, self.design)
        rows["complement"]["founders"] = rows["mixed"]["founders"]
        with self.assertRaises(ValueError):
            c.combine(rows, self.design)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA only")
    def test_cuda_births_and_accounting(self):
        device = deepcopy(self.make("mixed", debug=False)).cuda()
        c.inspect(c.measure(device, 203, self.design), self.design)
