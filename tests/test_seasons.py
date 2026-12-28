import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import torch

from alife.core import Layout, RandomStream
from alife.experiments import seasons as s
from alife.habitats.seasons import MotionEye
from alife.neural.revision import Revision


class SeasonalMemory(unittest.TestCase):
    def test_heritable_and_external_retentions_have_identical_dynamics(self):
        brain = s.controller(s.ROOT, s.SEEDS[0])
        model = brain.memory
        other = Revision(model.base)
        layout = Layout(2, 4, torch.device("cpu"))
        readings = torch.randn(2, 4, 8)
        outcomes = torch.randint(0, 2, (2, 4, 2))
        rates = torch.rand(2, 4, 2)
        state, regulated = model.initial(layout), other.initial(layout)
        for i in range(11):
            feedback = outcomes.roll(i, 1)
            state = model.write(
                state, readings, feedback, layout.founders(), retention=rates
            )
            regulated, _ = other.step(
                regulated, readings, feedback, layout.founders(), override=rates
            )
            for key in state:
                torch.testing.assert_close(state[key], regulated[key])
        with self.assertRaises(ValueError):
            model.write(
                state, readings, outcomes, layout.founders(), retention=rates[..., 0]
            )

    def test_independent_balanced_founders_and_neutral_expression(self):
        layout = Layout(13, 18, torch.device("cpu"))
        genes = s.Persistence()
        silent = s.Persistence(express=False)
        key = RandomStream(711, "cpu")
        initial = genes.founders(layout, key)
        same = silent.founders(layout, key)
        self.assertTrue(torch.equal(initial["traits"], same["traits"]))
        self.assertTrue(same["retention"].eq(0.5).all())
        traits = initial["traits"][:, :9]
        self.assertFalse(torch.equal(traits[:, :, 0], traits[:, :, 1]))
        self.assertTrue(traits.mean(1).eq(0.5).all())
        changed = genes.inherit(initial, key)
        self.assertTrue(torch.equal(changed["lineage"], initial["lineage"]))
        self.assertTrue((changed["traits"] - initial["traits"]).abs().le(0.125).all())
        self.assertTrue(torch.equal(changed["retention"], changed["traits"][..., :2]))
        self.assertFalse(torch.equal(changed["traits"], initial["traits"]))

    def test_changes_are_hidden_even_when_a_peer_occludes_a_surface(self):
        cfg = replace(s.BASE, interval=6, surfaces=1)
        engine = s.setup(s.ROOT, s.SEEDS[0], "switch", "active", base=cfg)
        state = engine.start(7, seed=713)
        pop = state.groups["residents"]
        pop.body["position"].fill_(1.0)
        pop.body["position"][:, 1, 0] += 0.4
        pop.body["position"][:, 2:, :] += 1.5
        pop.body["velocity"][:, 0, 1] = 0.06
        pop.body["velocity"][:, 1, 0] = 0.04
        state.fields["surfaces.position"].fill_(1.0)
        state.fields["surfaces.position"][..., 0] += 0.8
        state.fields["surfaces.active"].fill_(True)
        sensor = MotionEye(cfg)
        viewed = sensor(state, "residents", None)
        self.assertTrue(viewed["present"][:, 0, 0].all())
        torch.testing.assert_close(
            viewed["spectrum"][:, 0, 0, :6], pop.body["material"][:, 1]
        )
        torch.testing.assert_close(
            viewed["spectrum"][:, 0, 0, 6], torch.full((7,), -3.0)
        )
        state.fields["positive"].logical_not_()
        state.fields["speed_first"].logical_not_()
        state.fields["positive_above"].logical_not_()
        torch.testing.assert_close(
            viewed, sensor(replace(state, tick=6), "residents", None)
        )

    def test_actual_relative_impact_and_sign_switch(self):
        cfg = replace(s.BASE, interval=6, surfaces=1, turnover=0.0, replenish=0.0)
        design = s.Design(worlds=3, founders=2, capacity=2)
        sim = s.setup(
            s.ROOT, s.SEEDS[0], "switch", "active", design=design, base=cfg, debug=True
        )
        state = sim.start(3, seed=719)
        fields = state.fields
        pop = state.groups["residents"]
        pop.body["position"][:, 0] = 1.0
        pop.body["position"][:, 1] = 2.0
        fields["surfaces.position"].fill_(1.0)
        fields["surfaces.velocity"][..., :] = torch.tensor([0.12, 0.0])
        fields["surfaces.active"].fill_(True)
        fields["positive"].fill_(False)
        fields["positive_above"].fill_(True)
        fields["speed_first"].fill_(False)
        self.assertFalse(sim.habitat.consequences(state).any())
        new = replace(state, tick=6)
        self.assertTrue(sim.habitat.consequences(new).all())
        reverse = s.setup(
            s.ROOT, s.SEEDS[0], "reverse", "active", design=design, base=cfg
        )
        self.assertTrue(reverse.habitat.consequences(new).all())
        self.assertFalse(reverse.habitat.consequences(replace(new, tick=12)).any())
        step = sim(new)
        k = step.state.groups["residents"]
        torch.testing.assert_close(
            k.body["impact"][:, 0] + k.body["velocity"][:, 0],
            fields["surfaces.velocity"][:, 0],
        )
        obs = sim.groups["residents"].sensor(step.state, "residents", None)
        torch.testing.assert_close(obs["last_touch"][:, 0, 6], torch.ones(3))
        self.assertTrue(obs["last_touch"][:, 0, 7].eq(1).all())
        self.assertTrue(obs["last_touch"][:, 1].eq(0).all())
        self.assertTrue(k.body["feedback"][:, 0, 0].eq(1).all())
        self.assertFalse(k.memory["valid"].any())
        later = sim(step.state).state.groups["residents"]
        self.assertTrue(later.memory["valid"][:, 0, 0].all())

    def exercise(self, device):
        design = s.Design(worlds=5, founders=3, capacity=6, schedule=(3, 8, 12))
        base = replace(
            s.BASE,
            life=replace(s.BASE.life, lifespan=8, birth_at=1.8, mature=1, transfer=0.8),
            interval=4,
        )
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder)
            opt = {"design": design, "base": base, "seeds": s.SEEDS[:1]}
            rows = s.study(s.ROOT, out, device, **opt)
            self.assertEqual(rows, s.study(s.ROOT, out, **opt, audit=True))
            summary = s.summarize(rows)
            self.assertGreater(summary["means"]["active.reverse"]["births"][-1], 0)
            for item in rows[0].values():
                self.assertLess(item["max_trait_error"], 2e-5)
                self.assertLess(item["max_energy_error"], 0.002)
            path = out / str(s.SEEDS[0]) / "active.stable.json.gz"
            data = s.load(path)
            data["data"]["checkpoints"]["causes"][0][0][1][0] += 0.1
            s.save(path, data)
            with self.assertRaisesRegex(ValueError, "Unaccounted"):
                s.study(s.ROOT, out, **opt, audit=True)

    def test_population_records(self):
        self.exercise("cpu")

    @unittest.skipUnless(torch.cuda.is_available(), "Requires CUDA")
    def test_population_records_cuda(self):
        self.exercise("cuda")
