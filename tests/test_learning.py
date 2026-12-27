import tempfile
import unittest
from pathlib import Path

import torch

from alife.core import Layout, RandomStream
from alife.experiments.adaptation import Fit, design, export, restore, train
from alife.habitats.sampling import Trial, assay, offered
from alife.learning.returns import advantages
from alife.learning.sampling import objective, rollout
from alife.neural.memory import Episodes, PlasticMap
from alife.neural.regulation import Kinetics, Regulator, reservoirs
from alife.neural.sites import SiteBrain, SiteSpec, budget, categorical

CPU = torch.device("cpu")


class PrivateStateTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(161)
        self.layout = Layout(4, 3, CPU)

    def test_kinetics_no_leak_or_spontaneous_secretion(self):
        keep = torch.tensor([0.7, 0.9])
        control = Kinetics(keep, torch.ones(2))
        pool = torch.rand(100, 2)
        torch.testing.assert_close(control(pool, pool * 0), pool * keep)
        torch.testing.assert_close(
            control(pool, torch.ones_like(pool)), torch.ones_like(pool)
        )
        inhibitory = Kinetics(
            keep, torch.ones(2), torch.tensor([[0.0, 10.0], [0.0, 0.0]])
        )
        result = inhibitory(torch.tensor([[1.0, 0.0]]), torch.ones(1, 2))
        self.assertLess(result[0, 1].item(), 0.1)
        self.assertAlmostEqual(result[0, 0].item(), 1.0)
        with self.assertRaises(ValueError):
            Kinetics(torch.ones(2), torch.tensor([0.1, 1.01]))

    def test_private_phase_and_history(self):
        r = Regulator(2, 4, reservoirs(3), frames=3, period=3)
        start = r.initial(self.layout)
        x = self.layout.full(0.33, 2)
        one = r(x, start)
        two = r(x * 2, one)
        three = r(x * 3, two)
        four = r(x * 4, three)
        torch.testing.assert_close(one["drive"], three["drive"])
        self.assertFalse(torch.equal(one["pool"], three["pool"]))
        self.assertFalse(torch.equal(one["drive"], four["drive"]))
        torch.testing.assert_close(four["history"][..., 0, :], x * 2)
        torch.testing.assert_close(four["history"][..., 2, :], x * 4)
        fresh = r.initial(self.layout)
        torch.testing.assert_close(start, fresh)
        fresh["phase"][0, 1] = 2
        next_state = r(x, fresh)
        self.assertEqual(next_state["pool"][0, 1].sum().item(), 0)
        self.assertGreater(next_state["pool"][0, 0].sum().item(), 0)

    def test_bounded_event_memory(self):
        e = Episodes(3, 2, 2)
        state = e.initial(self.layout)
        keys = torch.eye(3).expand(4, 3, 3, 3)
        valid = self.layout.founders(2)
        self.assertFalse(e(keys, state).any())
        for i in range(3):
            state = e.write(state, keys[:, :, i], self.layout.full(i + 1, 2), valid)
        self.assertTrue(state["occupied"][:, :2].all())
        self.assertFalse(state["occupied"][:, 2].any())
        recall = e(keys, state)
        self.assertLess(recall[1, 0, 0, 0].item(), 0.03)
        self.assertGreater(recall[2, 0, 2, 0].item(), 2.5)
        self.assertEqual(recall[:, 2].sum().item(), 0)

    def test_learning_is_private(self):
        layer = PlasticMap(3, 2, 4, retention=1)
        key = torch.tensor([1.0, 0.0, 0.0]).expand(4, 3, 3)
        state = layer.initial(self.layout)
        valid = self.layout.founders(1)
        w, rate = layer.write(
            state, key, self.layout.full(1.0, 2), self.layout.zeros(4), valid
        )
        self.assertTrue(w[:, 0, 0].gt(0).all())
        self.assertFalse(w[:, 1:].any())
        self.assertFalse(w[:, :, 1:].any())
        self.assertFalse(state.any())
        self.assertTrue(rate.le(1).all())
        v, _ = layer.write(w, key, self.layout.zeros(2), self.layout.zeros(4), valid)
        self.assertTrue((v[:, 0, 0] < w[:, 0, 0]).all())

    def test_categorical_boundaries_and_single_site(self):
        p = torch.tensor([[0.25, 0.0, 0.75]]).expand(4, -1)
        choice = categorical(p, torch.tensor([0.24, 0.25, 0.0, 0.99999]))
        torch.testing.assert_close(choice, torch.tensor([0, 2, 0, 2]))
        self.assertEqual(categorical(torch.ones(9, 1), torch.rand(9)).sum(), 0)

    def test_learning_gradient_paths_and_budget(self):
        t = Trial(steps=9)
        schedule = offered(t, self.layout, RandomStream(2, "cpu"))
        draw = torch.rand(t.steps, *self.layout.shape)
        for name in ["hybrid", "latent", "recurrent"]:
            spec = design(name, t.features)
            self.assertLess(
                abs(budget(spec)["parameters"] - budget(SiteSpec())["parameters"]), 50
            )
            brain = SiteBrain(spec)
            loss, _ = objective(
                brain, schedule, draw, anchor=0.5 if name == "hybrid" else 0.0
            )
            loss.backward()
            for key, p in brain.named_parameters():
                self.assertIsNotNone(p.grad, key)
                self.assertTrue(p.grad.isfinite().all(), key)

    def test_permutation_of_sites(self):
        brain = SiteBrain(SiteSpec())
        memory = brain.initial(self.layout, {})
        p = torch.tensor([3, 0, 2, 1])
        for _ in range(5):
            x = {"sites": torch.rand(4, 3, 4, 6), "feedback": torch.rand(4, 3, 2)}
            a = brain.step(x, memory, {})
            b = brain.step({**x, "sites": x["sites"][:, :, p]}, memory, {})
            torch.testing.assert_close(
                a.signals["logits"][:, :, p], b.signals["logits"]
            )
            torch.testing.assert_close(a.actions["site"], p[b.actions["site"]])
            torch.testing.assert_close(a.memory, b.memory)
            memory = a.memory

    def test_termination_splits_credit(self):
        r = torch.tensor([1.0, 1.0, 200.0, 100.0])
        a, v = advantages(
            r,
            r * 0,
            gamma=1.0,
            trace=1.0,
            continues=torch.tensor([True, False, True, False]),
        )
        torch.testing.assert_close(a, v)
        torch.testing.assert_close(v, torch.tensor([2.0, 1.0, 300.0, 100.0]))


class AssayTests(unittest.TestCase):
    def test_fast_rollout_matches_engine(self):
        for device in [CPU] + (
            [torch.device("cuda:0")] if torch.cuda.is_available() else []
        ):
            for method in ["hybrid", "recurrent"]:
                torch.manual_seed(111)
                trial = Trial(steps=12)
                brain = SiteBrain(design(method, trial.features)).to(device)
                sim = assay(brain, trial, slots=3, debug=True).to(device)
                seed = 134
                state = sim.start(8, seed=seed)
                schedule = offered(
                    trial,
                    Layout(8, 3, device),
                    RandomStream(seed, device, "initial", "habitat"),
                )
                draws = torch.stack(
                    [
                        RandomStream(
                            seed,
                            device,
                            "step",
                            str(i),
                            "populations",
                            "subjects",
                            "controller",
                        ).uniform(8, 3)
                        for i in range(trial.steps)
                    ]
                )
                responses = rollout(brain, schedule, draws, diagnostics=True)
                for i in range(trial.steps):
                    step = sim(state)
                    record = step.records["subjects"]
                    self.assertEqual(set(record.observations), {"feedback", "sites"})
                    torch.testing.assert_close(
                        record.observations["sites"], schedule.sites[i]
                    )
                    torch.testing.assert_close(
                        record.actions["site"], responses.actions[i]
                    )
                    torch.testing.assert_close(
                        record.events["net"], responses.rewards[i]
                    )
                    for name, tensor in record.signals.items():
                        torch.testing.assert_close(tensor, responses.signals[name][i])
                    state = step.state
                torch.testing.assert_close(
                    state.groups["subjects"].body["balance"], responses.rewards.sum(0)
                )

    def test_blind_to_future_and_hidden_outcomes(self):
        sim = assay(SiteBrain(SiteSpec()), Trial(), debug=True)
        state = sim.start(18)
        alternate = state.clone()
        alternate.fields["outcomes"] = 1 - state.fields["outcomes"]
        alternate.fields["change"] *= 0
        alternate.fields["surfaces"][:, 1:] *= 0
        a = sim(state).records["subjects"]
        b = sim(alternate).records["subjects"]
        torch.testing.assert_close(a.observations, b.observations)
        torch.testing.assert_close(a.signals, b.signals)
        torch.testing.assert_close(a.actions, b.actions)
        torch.testing.assert_close(a.events["net"], -b.events["net"])

    def test_export_preserves_all_parameters(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "policy.json.gz"
            brain, report = train(
                "hybrid",
                99,
                Fit(batches=2, worlds=8),
                Trial(steps=6),
                "cpu",
                verbose=False,
            )
            export(path, brain, report)
            other, log = restore(path)
            self.assertEqual(log, report)
            torch.testing.assert_close(
                other.state_dict(), brain.state_dict(), rtol=0, atol=0
            )

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA graph test")
    def test_graph_equivalent_to_eager(self):
        for method in ["hybrid", "recurrent"]:
            a, reps = train(
                method,
                210,
                Fit(batches=8, worlds=48),
                Trial(steps=12),
                "cuda",
                graph=True,
                verbose=False,
            )
            b, ref = train(
                method,
                210,
                Fit(batches=8, worlds=48),
                Trial(steps=12),
                "cuda",
                graph=False,
                verbose=False,
            )
            torch.testing.assert_close(a.state_dict(), b.state_dict())
            self.assertEqual(reps["curve"], ref["curve"])


if __name__ == "__main__":
    unittest.main()
