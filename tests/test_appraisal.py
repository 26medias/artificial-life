import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import torch

from alife.analysis.anticipation import Observer, evaluate
from alife.core import Layout, RandomStream
from alife.experiments.appraisal import Fit, export, read, train
from alife.habitats.current import Current, Flow, build, stream
from alife.learning.appraisal import batch, prediction_loss, rollout
from alife.neural.appraisal import MODES, Appraisal


class AppraisalTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(688)
        self.layout = Layout(17, 2, torch.device("cpu"))
        self.world = Current(steps=9, sites=3)

    def test_emission_selection_and_residence(self):
        stable = stream(
            replace(self.world, persist=1, switch=1, noise=0),
            self.layout,
            RandomStream(1, "cpu"),
        )
        self.assertFalse(stable.born.any())
        self.assertTrue((stable.regime[1:] != stable.regime[:-1]).all())
        for x in (stable.surfaces, stable.consequences):
            ordered = x.sort(-2).values
            self.assertTrue((ordered == ordered[:1]).all())
        changed = stream(
            replace(self.world, persist=0, reliable=1),
            self.layout,
            RandomStream(2, "cpu"),
        )
        self.assertTrue(
            (changed.born == torch.arange(self.world.steps)[:, None, None, None]).all()
        )
        self.assertTrue(
            (changed.consequences[..., 0] == changed.regime.unsqueeze(-1)).all()
        )

    def test_no_leakage_when_refusing(self):
        world, draws = batch(self.world, self.layout, 541, 20)
        brain = Appraisal()
        forced = torch.zeros_like(draws, dtype=torch.long)
        a = rollout(brain, world, draws, forced=forced)
        b = rollout(
            brain,
            replace(
                world,
                consequences=world.consequences.flip(-1),
                regime=~world.regime,
                born=world.born + 51,
            ),
            draws,
            forced=forced,
        )
        torch.testing.assert_close(a, b, atol=0, rtol=0)
        self.assertFalse(a["feedback"].any())
        self.assertFalse(a["recall"].any())
        error = prediction_loss(a["levels"], a["feedback"])
        self.assertEqual(float(error.detach()), 0)
        error.backward()
        self.assertTrue(
            all(p.grad is None or not p.grad.any() for p in brain.parameters())
        )

    def test_rollout_matches_physical_runtime(self):
        for mode in MODES:
            brain = Appraisal(mode=mode, greedy=True)
            sim = build(self.world, brain, slots=2, debug=True)
            state = sim.start(self.layout.worlds, seed=78)
            flow = Flow(**{k: v.transpose(0, 1) for k, v in state.fields.items()})
            j = rollout(brain, flow, None)
            for i in range(self.world.steps):
                step = sim(state)
                r = step.records["bodies"]
                self.assertEqual(set(r.observations), {"sites", "feedback"})
                torch.testing.assert_close(r.actions["intake"], j["choice"][i])
                torch.testing.assert_close(r.events["touch"], j["feedback"][i])
                torch.testing.assert_close(r.signals, {k: j[k][i] for k in r.signals})
                state = step.state

    def test_permutation_equivariance_and_private_state(self):
        brain = Appraisal()
        x = torch.rand(17, 2, 3, 6)
        memory = brain.initial(self.layout, {})
        feedback = self.layout.zeros(2)
        original = brain.step({"sites": x, "feedback": feedback}, memory)
        other = brain.step({"sites": x.flip(-2), "feedback": feedback}, memory)
        torch.testing.assert_close(
            original.signals["probability"],
            other.signals["probability"][..., [0, 3, 2, 1]],
        )
        agent = brain.step(
            {"sites": x[:1, :1], "feedback": feedback[:1, :1]},
            {k: v[:1, :1] for k, v in memory.items()},
        )
        torch.testing.assert_close(
            original.signals["probability"][:1, :1], agent.signals["probability"]
        )

    def test_training_export(self):
        for mode in MODES:
            model, info = train(mode, 883, self.world, Fit(batches=2, worlds=5), "cpu")
            with tempfile.TemporaryDirectory() as tmp:
                p = Path(tmp) / "brain.json.gz"
                export(p, model, info)
                other, r = read(p)
                self.assertEqual(info, r)
                torch.testing.assert_close(
                    model.state_dict(), other.state_dict(), rtol=0, atol=0
                )


class ReferenceTests(unittest.TestCase):
    def test_updates_only_after_feedback(self):
        obs = Observer(0.9, 0.1)
        events = torch.tensor([[0, 0], [1, 0], [0, 0], [0, 1], [0, 0]])
        x = obs.filter(events)
        self.assertEqual(x[0], x[1])
        self.assertAlmostEqual(float(x[2]), 0.82)
        self.assertAlmostEqual(float(x[3]), 0.756)
        self.assertTrue(x[4] < 0.5)
        with self.assertRaises(ValueError):
            obs.filter(torch.ones(4, 2))

    def test_bellman_values_in_limiting_cases(self):
        for o in (Observer(0.5, 0.1), Observer(0.98, 0.5)):
            self.assertAlmostEqual(o.solve(8, intervals=20)[-1, 10].item(), 0)
        perfect = Observer(1.0, 0.0)
        values = perfect.solve(6, intervals=12)
        self.assertAlmostEqual(values[-1, 6].item(), 2.5)
        feedback = torch.tensor([[[1, 0], [0, 1]]] * 6)
        accept = torch.tensor([[1.0, 1.0]] + [[1.0, 0.0]] * 5)
        signals = evaluate(perfect, feedback, accept, values)
        self.assertEqual(float(signals["regret"].sum()), 0)
        accept[1:, 1] = 1.0
        signals = evaluate(perfect, feedback, accept, values)
        self.assertEqual(float(signals["regret"].sum()), 5)

    def test_grid_cross_check_with_exact_tree(self):
        o = Observer(0.85, 0.075)

        def tree(p, n):
            if not n:
                return 0.0
            gain = p * 0.85 + (1 - p) * 0.15

            def following(q):
                return tree(0.075 + 0.85 * q, n - 1)

            return max(
                following(p),
                2 * gain
                - 1
                + gain * following(0.85 * p / gain)
                + (1 - gain) * following(0.15 * p / (1 - gain)),
            )

        values = o.solve(7, intervals=16384)
        self.assertAlmostEqual(tree(0.5, 7), float(values[-1, 8192]), places=6)
