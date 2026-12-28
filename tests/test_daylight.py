import tempfile
import unittest
from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import torch

from alife.experiments import daylight as d
from alife.experiments.archive import load
from alife.habitats.daylight import Cycle, Daylight

GROUP = d.GROUP
SEED = d.SEEDS[0]


def models():
    return d.actors(d.t.n.read(d.t.ROOT, SEED))


class DaylightTests(unittest.TestCase):
    def test_cycle_and_receptor_limits(self):
        self.assertEqual(
            [Cycle(1, 2).lit(i) for i in range(5)], [True, False, False, True, False]
        )
        self.assertTrue(Cycle(2, 0).lit(99))
        self.assertFalse(Cycle(0, 3).lit(0))
        with self.assertRaises(ValueError):
            Cycle(0, 0)
        with self.assertRaises(ValueError):
            Daylight(d.c.BASE, d.CHEMISTRY)
        with self.assertRaises(ValueError):
            d.Trial("learn", swap=True)
        with self.assertRaises(ValueError):
            d.Trial("learn", "bad")

    @torch.inference_mode()
    def test_surface_and_body_traces_start_one_tick_later(self):
        sim = d.build(models(), d.comparisons()["mixed"], debug=True)
        eye = sim.groups[GROUP].sensor
        state = sim.start(2, seed=63)
        pop = state.groups[GROUP]
        self.assertFalse(eye(state, GROUP, None)["odor"].any())
        before = state.tensors(clone=True)
        step = sim(state)
        torch.testing.assert_close(state.tensors(), before, atol=0, rtol=0)
        fields = step.state.fields
        n = d.c.BASE.surfaces
        mass = fields["pulse.amount"][:, 0].sum(-1)
        torch.testing.assert_close(mass[:, :n], state.fields["surfaces.active"].float())
        torch.testing.assert_close(mass[:, n:], 0.05 * pop.alive)
        torch.testing.assert_close(
            fields["pulse.position"][:, 0, n:], pop.body["position"]
        )
        self.assertFalse(fields["pulse.amount"][:, 1:].any())
        dark = replace(step.state, tick=48)
        night = eye(dark, GROUP, None)
        day = eye(step.state, GROUP, None)
        self.assertEqual(set(night), {"odor", "velocity", "fatigue", "feedback"})
        self.assertEqual(set(day), set(night) | {"light"})
        self.assertTrue(night["odor"].any())
        torch.testing.assert_close(night["odor"], day["odor"])
        torch.testing.assert_close(
            day["light"], eye.eye(step.state, GROUP, None)["spectrum"]
        )
        expected = torch.arange(9).expand(2, 8, 9)
        torch.testing.assert_close(pop.body["wiring"][:, :8].sort(-1).values, expected)
        self.assertGreater(pop.body["wiring"][0, :8].unique(dim=0).size(0), 1)
        self.assertTrue(
            torch.equal(
                pop.body["wiring"][:, :8],
                step.state.groups[GROUP].body["wiring"][:, :8],
            )
        )

    @torch.inference_mode()
    def test_child_inherits_only_the_capacity_and_has_fresh_wiring(self):
        cfg = replace(
            d.c.BASE, life=replace(d.c.BASE.life, mature=1, birth_at=1.5, transfer=0.5)
        )
        sim = d.build(models(), d.comparisons()["mixed"], cfg=cfg, debug=True)
        state = sim.start(3, seed=75)
        pop = state.groups[GROUP]
        pop.age[:, :8] = 2
        pop.memory["association"][:, :8] = 0.6
        pop.memory["pool"][:, :8] = 0.4
        step = sim(state)
        new = step.state.groups[GROUP]
        born = step.records[GROUP].newborn
        self.assertGreater(int(born.sum()), 10)
        parent = new.parent.clamp_min(0)
        self.assertTrue(
            torch.equal(
                new.genes["variant"][born], pop.genes["variant"].gather(1, parent)[born]
            )
        )
        old_wires = pop.body["wiring"].gather(
            1, parent[..., None].expand_as(pop.body["wiring"])
        )
        child_wires = new.body["wiring"][born]
        self.assertTrue(
            torch.equal(
                child_wires.sort(-1).values, torch.arange(9).expand_as(child_wires)
            )
        )
        self.assertTrue((old_wires[born] != child_wires).any())
        for key, value in new.memory.items():
            self.assertFalse(value[born].any(), key)

    @torch.inference_mode()
    def test_cycling_the_prediction_preserves_learning_and_day_actions(self):
        brains = models()
        engine = d.build(brains, d.Trial("learn"), cycle=Cycle(8, 2))
        state = engine.start(4, seed=352)
        for _ in range(8):
            result = engine(state)
            old = state.groups[GROUP]
            obs = result.records[GROUP].observations
            a, b = (brains[k].step(obs, old.memory, {}) for k in ("learn", "scrambled"))
            torch.testing.assert_close(a.signals, b.signals, atol=0, rtol=0)
            torch.testing.assert_close(a.memory, b.memory, atol=0, rtol=0)
            state = result.state
        obs = engine.groups[GROUP].sensor(state, GROUP, None)
        memory = state.groups[GROUP].memory
        original = brains["learn"].addresses(obs, memory)
        shuffled = brains["scrambled"].addresses(obs, memory)
        self.assertTrue(original[2][..., :6].any())
        self.assertTrue(
            torch.equal(original[2][..., :6].roll(1, -1), shuffled[2][..., :6])
        )
        self.assertTrue(torch.equal(original[2][..., 6:], shuffled[2][..., 6:]))
        torch.testing.assert_close(original[1], shuffled[1])

    def test_matched_counts_zero_control_audit_and_replay(self):
        design = replace(d.DEFAULT, worlds=4, seed=173001, schedule=(48, 53))
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            kwargs = {"design": design, "seeds": [SEED]}
            fits = d.study(out, **kwargs)
            values = fits[SEED]["metrics"]
            self.assertEqual(values["mixed"]["advantage"][0], 0)
            self.assertGreater(values["learn"]["dusk.tv"][0], 0)
            self.assertEqual(values["absent"]["dusk.tv"][0], 0)
            self.assertEqual(fits, d.study(out, audit=True, **kwargs))
            rows = {
                k: load(out / f"{k}-{SEED}.json.gz")["results"] for k in d.comparisons()
            }
            # An observer can replay an arm without relying on the saved summary.
            sim = d.build(models(), d.comparisons()["mixed"])
            self.assertEqual(rows["mixed"], d.measure(sim, design.seed, design))
            damaged = deepcopy(rows["mixed"])
            damaged["phases"][0][0][0][1] += 1
            with self.assertRaises(ValueError):
                d.inspect(damaged, d.comparisons()["mixed"], design)
            rows["absent"]["dusk"][0][0][1] = 1
            with self.assertRaises(ValueError):
                d.combine(rows, design)

    def test_cuda_lineage_and_private_memory_checks(self):
        if not torch.cuda.is_available():
            self.skipTest("CUDA only")
        design = replace(d.DEFAULT, worlds=4, seed=173001, schedule=(48, 96))
        trial = d.comparisons()["mixed"]
        engine = d.build(models(), trial).cuda()
        row = d.measure(engine, design.seed, design)
        stats = d.inspect(row, trial, design)
        self.assertLess(stats["energy_error"], 0.002)
        self.assertGreater(stats["means"]["dusk.tv"][0], 0)
