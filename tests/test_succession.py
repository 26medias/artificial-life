import copy
import unittest
from dataclasses import replace

import torch

from alife.experiments import succession as exp
from alife.habitats.succession import Life


class SuccessionTests(unittest.TestCase):
    def setUp(self):
        self.small = Life(
            founders=4,
            capacity=6,
            mature=1,
            age_min=12,
            age_max=32,
            birth_at=2.1,
            transfer=0.8,
        )
        self.ground = replace(exp.GROUND, reserve=2.4)
        self.first = (torch.full((50,), 0.15), True)
        self.second = (torch.full((50,), -0.2), False)

    def trial(self, *, life=None, ground=None, limited=False, device="cpu"):
        return exp.community(
            self.first,
            self.second,
            2,
            life=life or self.small,
            ground=ground or self.ground,
            limited=limited,
            device=device,
        )

    def test_mixed_morphology_gates_only_the_eye(self):
        sim = self.trial()
        state = sim.start(24, seed=83)
        p = state.groups["cohort"]
        self.assertTrue(p.genes["label"].sum(1).eq(2).all())
        self.assertEqual(p.genes["label"].eq(p.body["sighted"]).all().item(), True)
        sensor = sim.groups["cohort"].sensor
        ref = sim(state).records["cohort"].observations
        other = state.clone()
        other.groups["cohort"].body["sighted"].fill_(True)
        alt = sim(other).records["cohort"].observations
        torch.testing.assert_close(alt["samples"], ref["samples"])
        blind = p.alive & ~p.body["sighted"]
        self.assertTrue(alt["present"][blind].any())
        self.assertFalse(ref["present"][blind].any())
        self.assertTrue(sensor.contact)
        self.assertEqual(
            set(ref), {"present", "material", "motion", "touch", "proximity", "samples"}
        )

    def test_birth_is_an_exact_debit_and_clonal_transfer(self):
        sim = self.trial()
        before = sim.start(8, seed=9)
        step = sim(before)
        record = step.records["cohort"]
        p, q = before.groups["cohort"], step.state.groups["cohort"]
        self.assertTrue(record.reproduced.sum(1).eq(2).all())
        self.assertTrue(record.events["eligible"].sum(1).eq(4).all())
        self.assertTrue(record.newborn.sum(1).eq(2).all())
        expected = p.body["energy"] + record.events["received"] - record.events["loss"]
        expected -= self.small.transfer * record.reproduced
        expected += self.small.transfer * record.newborn
        torch.testing.assert_close(q.body["energy"], expected)
        self.assertTrue(q.age[record.newborn].eq(0).all())
        self.assertTrue(q.generation[record.newborn].eq(1).all())
        for w, i in record.newborn.nonzero().tolist():
            j = q.parent[w, i].item()
            self.assertTrue(record.reproduced[w, j])
            for k, value in p.genes.items():
                torch.testing.assert_close(value[w, j], q.genes[k][w, i])
            pos = q.body["position"][w]
            d = exp.ARENA.box.displacement(pos[i] - pos[j]).norm()
            self.assertAlmostEqual(float(d), 2.1 * exp.ARENA.radius, places=5)

    def test_excess_stays_under_the_same_body_without_reallocation(self):
        ground = replace(self.ground, reserve=3.2, cost=0.001)
        first = self.trial(ground=ground)
        other = self.trial(ground=ground, limited=True)
        s = first.start(8, seed=51)
        s.fields["surface"][..., 1].fill_(0.9)
        a, b = first(s), other(s)
        torch.testing.assert_close(
            a.state.tensors()["groups"], b.state.tensors()["groups"], atol=0, rtol=0
        )
        r, u = a.records["cohort"].events, b.records["cohort"].events
        self.assertTrue(r["discarded"].sum() > 0)
        self.assertFalse(u["discarded"].any())
        torch.testing.assert_close(u["returned"], r["discarded"])
        torch.testing.assert_close(r["received"], u["received"] + u["returned"])
        delta = b.state.fields["surface"] - a.state.fields["surface"]
        self.assertFalse(delta[..., 1].any())
        grid = first.habitat.grid
        points = a.state.groups["cohort"].body["position"]
        expected = grid.deposit(
            torch.zeros_like(delta[..., :1]),
            points,
            u["returned"][..., None],
            linear=False,
        )
        torch.testing.assert_close(expected[..., 0], delta[..., 0])
        self.assertTrue(b.state.fields["surface"].max() <= 1.000001)

    def test_no_revival_and_accurate_clock(self):
        life = replace(self.small, age_min=3, age_max=3, birth_at=3.2, mature=2)
        cfg = exp.Design(8, schedule=(1, 2, 3, 7))
        history = exp.census(self.trial(life=life), cfg, 472)
        summary = exp.inspect(history, cfg, life, self.ground, limited=False)
        self.assertEqual(summary["duration"], [1, 2, 2, 2])
        self.assertEqual(summary["expired"], [0, 0, 4, 4])
        self.assertEqual(summary["active"], [1, 1, 0, 0])
        bad = copy.deepcopy(history)
        bad["history"]["duration"][-1][0] += 1
        with self.assertRaises(ValueError):
            exp.inspect(bad, cfg, life, self.ground, limited=False)

    def history(self, device):
        cfg = exp.Design(8, schedule=(1, 15, 30, 60))
        for limited in [False, True]:
            sim = self.trial(device=device, limited=limited)
            h = exp.census(sim, cfg, 43)
            result = exp.inspect(h, cfg, self.small, self.ground, limited=limited)
            self.assertLess(max(result["stock_error"]), 0.001)
            self.assertLess(max(result["energy_error"]), 0.001)
            self.assertEqual(h, exp.census(sim, cfg, 43))
            for key in ("lost", "births", "stock", "present", "founders"):
                wrong = copy.deepcopy(h)
                entry = wrong["history"][key][-1]
                if key == "stock":
                    entry[2] -= 3
                else:
                    entry[3][1] += 99
                with self.assertRaises(ValueError):
                    exp.inspect(wrong, cfg, self.small, self.ground, limited=limited)

    def test_census(self):
        self.history("cpu")

    def test_cuda_census(self):
        if not torch.cuda.is_available():
            self.skipTest("CUDA only")
        self.history("cuda")
