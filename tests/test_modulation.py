import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import torch

from alife.core import Layout, RandomStream
from alife.experiments.adaptation import Trainer, batch, restore
from alife.experiments.evaluate_modulation import simulate, violations
from alife.experiments.level_control import intervene, paired
from alife.experiments.modulation import CONFIG, POLICIES, TRIAL, build, export, read
from alife.experiments.retention import STORES, transplant
from alife.habitats.sampling import Trial, assay, offered
from alife.neural.memory import Associations
from alife.neural.regulation import FittedKinetics, Kinetics, reservoirs
from alife.neural.sites import SiteSpec


class ModulationTests(unittest.TestCase):
    def setUp(self):
        self.layout = Layout(4, 2, torch.device("cpu"))
        self.model = build(POLICIES, 401, "leaky")

    def test_fitted_kinetics_start_at_original_and_stay_bounded(self):
        initial = reservoirs(2)
        fit = FittedKinetics(initial)
        pool = torch.rand(4, 3, 2)
        drive = torch.rand(4, 3, 2)
        torch.testing.assert_close(fit(pool, drive), initial(pool, drive))
        fit(pool, drive).sum().backward()
        for p in fit.parameters():
            self.assertTrue((p.grad > 0).all())
        with torch.no_grad():
            fit.keep.fill_(1000)
            fit.fill.fill_(-1000)
        torch.testing.assert_close(fit(pool, drive), pool)
        with self.assertRaises(ValueError):
            FittedKinetics(Kinetics(torch.zeros(2), torch.ones(2)))

    def test_weight_tracks_record_after_merge(self):
        mem = Associations(3, 2, 2, weighted=True)
        state = mem.initial(self.layout)
        valid = self.layout.founders(1)
        keys = torch.eye(3).expand(4, 2, 3, 3)
        for index in (0, 1, 1):
            state["strength"] = state["strength"] * 0.5
            state = mem.write(
                state, keys[..., index, :], self.layout.full(index, 2), valid
            )
        self.assertEqual(state["strength"][0, 0].tolist(), [1, 0.25])
        self.assertFalse(state["strength"][:, 1].any())
        self.assertAlmostEqual(
            mem(keys, state)[0, 0, 0, -1].item(), 0.25 / 0.35, places=6
        )
        with self.assertRaises(ValueError):
            SiteSpec(weighted=True)

    @torch.no_grad()
    def test_constant_one_restores_frozen_policy(self):
        old, _ = restore(POLICIES / "hybrid-401.json.gz")
        base = transplant(old, STORES["merge80"])
        rng = RandomStream(14, "cpu")
        data = offered(Trial(steps=9), self.layout, rng)
        a = self.model.initial(self.layout, {})
        b = base.initial(self.layout, {})
        for sites in data.sites:
            obs = {"feedback": rng.uniform(4, 2, 2), "sites": sites}
            draw = rng.uniform(4, 2)
            x = self.model.step(obs, a, {}, draw=draw, multiplier=self.layout.full(1.0))
            y = base.step(obs, b, {}, draw=draw)
            torch.testing.assert_close(x.actions, y.actions)
            torch.testing.assert_close(
                x.signals["logits"], y.signals["logits"], rtol=0, atol=0
            )
            a, b = x.memory, y.memory
        for k in b:
            torch.testing.assert_close(a[k], b[k])

    def test_only_modulator_learns_and_roundtrips(self):
        before = {k: v.clone() for k, v in self.model.state_dict().items()}
        schedule, draws = batch(self.layout, replace(TRIAL, steps=12), 1963, 0)
        metrics = Trainer(self.model, CONFIG).update(schedule, draws, 0)
        self.assertGreater(metrics["gradient"].item(), 0)
        for k, p in self.model.named_parameters():
            if k.startswith("base."):
                self.assertIsNone(p.grad)
                torch.testing.assert_close(before[k], p, rtol=0, atol=0)
            else:
                self.assertTrue(torch.isfinite(p.grad).all())
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "c.json.gz"
            export(path, self.model, {"seed": 401, "kind": "leaky"})
            twin, _ = read(path)
            torch.testing.assert_close(self.model.state_dict(), twin.state_dict())

    def test_engine_locality_and_birth_state(self):
        engine = assay(self.model, Trial(steps=8), slots=2, debug=True)
        state = engine.start(4, seed=143)
        pop = state.groups["subjects"]
        self.assertFalse(pop.memory["strength"].any())
        step = engine(state)
        pop = step.state.groups["subjects"]
        self.assertFalse(pop.memory["strength"].any())
        step = engine(step.state)
        self.assertTrue(
            step.state.groups["subjects"].memory["strength"][..., 0].eq(1).all()
        )
        obs = step.records["subjects"].observations
        result = self.model.step(obs, pop.memory, {})
        other = obs["feedback"].clone()
        other[2, 1] = 2
        twin = self.model.step({**obs, "feedback": other}, pop.memory, {})
        mask = torch.ones(4, 2, dtype=torch.bool)
        mask[2, 1] = False
        for k in result.memory:
            torch.testing.assert_close(result.memory[k][mask], twin.memory[k][mask])
        at_birth = self.model.step(obs, pop.memory, {}, intervention="reset")
        self.assertFalse(at_birth.memory["strength"].any())

    def test_rates_replay_and_feedback_latency(self):
        rng = RandomStream(439, "cpu")
        data = offered(Trial(steps=10), self.layout, rng)
        draws = rng.uniform(10, *self.layout.shape)
        a = simulate(self.model, data, draws)
        replay = simulate(self.model, data, draws, a["retention"])
        torch.testing.assert_close(a, replay)
        other = simulate(
            self.model, replace(data, effects=data.effects.flip(-1)), draws
        )
        for k in ("actions", "retention", "pool"):
            torch.testing.assert_close(a[k][0], other[k][0])
        self.assertFalse(torch.equal(a["retention"][1], other["retention"][1]))
        with self.assertRaises(ValueError):
            simulate(self.model, data, draws, a["retention"][1:])
        branches = violations(self.model, 8, "cpu")
        for branch in branches.values():
            self.assertAlmostEqual(
                branch["reverse"] - branch["repeat"], branch["difference"], places=6
            )

    def test_single_channel_intervention_preserves_donor_and_removes_hook(self):
        rng = RandomStream(6539, "cpu")
        data = offered(Trial(steps=10), self.layout, rng)
        trial = data, rng.uniform(10, *self.layout.shape)
        baseline = simulate(self.model, *trial)
        donor = baseline["pool"].roll(1, 1)
        original = donor.clone()
        x = intervene(self.model, trial, donor, (0,))
        torch.testing.assert_close(x["pool"][..., 0], donor[..., 0])
        torch.testing.assert_close(donor, original)
        torch.testing.assert_close(simulate(self.model, *trial), baseline)
        with self.assertRaises(ValueError):
            intervene(self.model, trial, donor, (5,))
        scores = paired(self.model, trial)["scores"]
        self.assertAlmostEqual(
            scores["intact"] - scores["first"], scores["loss_first"], places=6
        )

    def test_partial_exchange_keeps_offered_sites_and_balance(self):
        t = Trial(steps=12, materials=10, sites=10, probability=1.0, jitter=0)
        a = offered(replace(t, change="fixed"), self.layout, RandomStream(33, "cpu"))
        b = offered(replace(t, change="pair"), self.layout, RandomStream(33, "cpu"))
        self.assertTrue(torch.equal(a.sites, b.sites))
        self.assertTrue(torch.equal(a.effects[:6], b.effects[:6]))
        self.assertTrue((b.effects[..., 0].sum(-1) == 5).all())
        self.assertTrue(
            (a.effects[6:, ..., 0] != b.effects[6:, ..., 0]).sum(-1).eq(2).all()
        )

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_graph_matches_eager(self):
        layout = Layout(32, 1, torch.device("cuda"))
        models = [build(POLICIES, 401, "direct", "cuda") for _ in (0, 1)]
        trainers = [Trainer(m, CONFIG, graph=bool(i)) for i, m in enumerate(models)]
        for i in range(6):
            stats = [
                t.update(*batch(layout, replace(TRIAL, steps=12), 301, i), i)
                for t in trainers
            ]
            torch.testing.assert_close(stats[0], stats[1])
            torch.testing.assert_close(models[0].state_dict(), models[1].state_dict())
