import unittest
from dataclasses import replace

import torch

from alife.core import Layout, RandomStream
from alife.experiments.credit import GROUP, Adaptive, experiment
from alife.experiments.credit_course import Course
from alife.experiments.exchange_learning import JointLearner
from alife.neural.plasticity import SynapticGain
from alife.neural.reinforcement import FactoredActorCritic


def draws_for_engine(life, steps, extra=0):
    state = life.state
    shape = state.groups[GROUP].uid.shape
    rows = []
    for t in range(steps):
        r = RandomStream(
            state.seed, state.device, "step", str(t), "populations", GROUP, "controller"
        )
        draws = [r.fork(k).uniform(*shape) for k in ("motor", "pump")]
        if extra:
            draws.extend(r.fork("release").uniform(*shape, extra).unbind(-1))
        rows.append(torch.stack(draws))
    return torch.stack(rows)


class PlasticityTests(unittest.TestCase):
    def test_gains_apply_to_separate_blocks_without_rewriting_traces(self):
        policy = FactoredActorCritic({"a": 2, "b": 1}, 2)
        layout = Layout(2, 1, torch.device("cpu"))
        memory = policy.initial(layout)
        memory["experienced"].fill_(True)
        memory["actor_trace"].fill_(1.0)
        memory["critic_trace"].fill_(1.0)
        gains = torch.tensor([[[0.0, 2.0]], [[1.0, 0.0]]])
        options = {"a": layout.zeros(2, 2), "b": layout.zeros(2, 1)}
        _, h, _ = policy(
            memory,
            options,
            layout.zeros(2),
            layout.full(1),
            {"a": layout.zeros(), "b": layout.zeros()},
            actor_gain=policy.expand_gains(gains),
        )
        self.assertEqual(h["actor"].tolist(), [[[0.0, 0.0, 0.5]], [[0.25, 0.25, 0.0]]])
        torch.testing.assert_close(h["critic"], layout.full(0.10, 2))
        torch.testing.assert_close(h["actor_trace"], layout.full(0.8 * 0.65, 3))
        self.assertEqual(memory["actor"].abs().sum(), 0)
        for bad in (layout.zeros(), layout.zeros(1)):
            with self.assertRaises(ValueError):
                policy.expand_gains(bad)

    def test_permuting_sites_preserves_pool_and_reorders_attention(self):
        g = SynapticGain(4, 2, 3, latent=3, tied=True)
        layout = Layout(4, 2, torch.device("cpu"))
        s = g.initial(layout)
        x = torch.randn(4, 2, 11, 4)
        context = torch.randn(4, 2, 2)
        u, h, out = g(x, context, s, reconstruct=True)
        torch.testing.assert_close(u, layout.full(1, 3))
        self.assertEqual(out["reconstruction"].shape, (4, 2, 4))
        torch.testing.assert_close(out["attention"].sum(-1), layout.full(1))
        _, v, read = g(x.flip(-2), context, s)
        torch.testing.assert_close(h["pool"], v["pool"])
        torch.testing.assert_close(out["attention"], read["attention"].flip(-1))
        with torch.no_grad():
            g.readout.weight.normal_()
        next_gain, next_state, _ = g(x, context, h)
        torch.testing.assert_close(next_gain[..., 0], next_gain[..., 2])
        self.assertTrue((next_gain >= 0).all() and (next_gain <= g.limit).all())
        self.assertTrue(
            (next_state["pool"] > 0).all() and (next_state["pool"] < 1).all()
        )
        torch.testing.assert_close(s["pool"], layout.zeros(4))
        with self.assertRaises(ValueError):
            g(x[:, :, :0], context, h)

    def test_the_original_learner_is_nested_exactly(self):
        brain = Adaptive()
        sim = experiment(brain, debug=True)
        state = sim.start(12, seed=1231)
        basic = JointLearner()
        layout = sim.layouts(12)[GROUP]
        old = basic.initial(layout, {})
        for i in range(10):
            step = sim(state)
            rec = step.records[GROUP]
            stream = RandomStream(736 + i, "cpu")
            x = basic(rec.observations, old, {}, stream)
            y = brain(rec.observations, state.groups[GROUP].memory, {}, stream)
            torch.testing.assert_close(x.actions, y.actions, rtol=0, atol=0)
            for k, value in x.memory.items():
                torch.testing.assert_close(value, y.memory[k], rtol=0, atol=0)
            state = step.state
            old = {k: state.groups[GROUP].memory[k] for k in old}
        self.assertFalse(
            {"mount", "polarity", "uid", "contacts", "paid", "extracted"}
            & rec.observations.keys()
        )

    def test_ignored_readings_and_unobserved_actuator_connections(self):
        b = Adaptive()
        c = Course(b, "cpu")
        life, _ = c.batch(9, 2, 321)
        p = life.state.groups[GROUP]
        other = replace(
            p,
            body={
                **p.body,
                "polarity": -p.body["polarity"],
                "mount": (p.body["mount"] + 1) % 8,
            },
        )
        observations = [
            c.spec.sensor(s, GROUP, None)
            for s in (life.state, replace(life.state, groups={GROUP: other}))
        ]
        torch.testing.assert_close(*observations, atol=0, rtol=0)
        x = observations[0]
        changed = {
            k: torch.full_like(v, 5.0)
            if k
            in {
                "spectrum",
                "intake",
                "last_touch",
                "feedback",
                "impact",
                "fatigue",
                "velocity",
            }
            else v
            for k, v in x.items()
        }
        rng = RandomStream(75, "cpu")
        a, z = [b(obs, p.memory, {}, rng) for obs in (x, changed)]
        torch.testing.assert_close(a.memory, z.memory, atol=0, rtol=0)
        torch.testing.assert_close(a.actions, z.actions, atol=0, rtol=0)
        self.assertFalse(p.memory["experienced"].any())
        self.assertTrue(a.memory["experienced"].all())

    @torch.no_grad()
    def compare_runtime(self, device, **kwargs):
        brain = Adaptive(**kwargs).to(device)
        brain.gate.readout.weight[0].fill_(0.75)
        course = Course(brain, device)
        life, _ = course.batch(13, 12, 671)
        draws = draws_for_engine(life, 12, brain.draws)
        h = course.run(brain, life, draws, details=True)
        state = life.state
        for i in range(len(draws)):
            step = course.sim(state)
            rec = step.records[GROUP]
            torch.testing.assert_close(
                h.signals["gain"][i], rec.signals["gain"], rtol=0, atol=0
            )
            torch.testing.assert_close(
                {k: v[i] for k, v in h.events.items()}, rec.events, rtol=0, atol=0
            )
            state = step.state
        torch.testing.assert_close(state.tensors(), h.state.tensors(), rtol=0, atol=0)
        replay = course.run(brain, life, draws, override=h.signals["gain"])
        torch.testing.assert_close(
            state.tensors(), replay.state.tensors(), rtol=0, atol=0
        )

    def test_exact_execution(self):
        self.compare_runtime("cpu")
        self.compare_runtime("cpu", stochastic=True)
        self.compare_runtime("cpu", stochastic=True, budgeted=True)

    @unittest.skipUnless(torch.cuda.is_available(), "requires GPU")
    def test_exact_execution_cuda(self):
        self.compare_runtime("cuda")
        self.compare_runtime("cuda", stochastic=True)
        self.compare_runtime("cuda", stochastic=True, budgeted=True)

    def test_outer_derivative_window_does_not_change_lifetime(self):
        brain = Adaptive()
        course = Course(brain, "cpu")
        x = course.batch(9, 12, 213, 2)
        with torch.no_grad():
            brain.gate.readout.weight.fill_(1)
        full = course.run(brain, *x, training=True, details=True)
        short = course.run(brain, *x, training=True, details=True, truncate=3)
        torch.testing.assert_close(
            full.state.tensors(), short.state.tensors(), atol=0, rtol=0
        )
        torch.testing.assert_close(full.signals, short.signals, atol=0, rtol=0)
        self.assertFalse(short.net.requires_grad)
        short.signals["log_prob"].mean().backward()
        for layer in (
            brain.gate.codec[0],
            brain.gate.attend.keys,
            brain.gate.regulator.network[0],
            brain.gate.readout,
        ):
            self.assertTrue(torch.isfinite(layer.weight.grad).all())
            self.assertGreater(layer.weight.grad.abs().max(), 0)

    def test_budgeted_sampling_matches_exact_log_probability_and_gradient(self):
        gate = SynapticGain(2, 3, 2, budgeted=True)
        logits = torch.tensor([[[1.0, -1.0], [-0.5, 0.5]]], requires_grad=True)
        p = logits.softmax(-1)
        actual, log, h = gate.sample(3 * p, torch.tensor([[0.2, 0.9]]))
        target = torch.eye(2)[None]
        torch.testing.assert_close(actual, 3 * target)
        torch.testing.assert_close(log, (target * p.log()).sum(-1))
        torch.testing.assert_close(h, -(p * p.log()).sum(-1))
        log.sum().backward()
        torch.testing.assert_close(logits.grad, target - p)
        self.assertFalse(actual.requires_grad)
        with self.assertRaises(ValueError):
            gate.sample(3 * p, torch.zeros_like(p))

    def test_policy_update_lottery_changes_private_weights_only(self):
        brain = Adaptive(stochastic=True, budgeted=True)
        c = Course(brain, "cpu")
        life, d = c.batch(20, 4, 571)
        a, b = d.clone(), d.clone()
        a[:, 2] = 0.1
        b[:, 2] = 0.9
        one, two = [c.run(brain, life, x[:1], details=True) for x in (a, b)]
        torch.testing.assert_close(
            one.state.tensors(), two.state.tensors(), rtol=0, atol=0
        )
        one, two = [c.run(brain, life, x[:2], details=True) for x in (a, b)]
        a1, b1 = [h.state.groups[GROUP].memory for h in (one, two)]
        torch.testing.assert_close(a1["critic"], b1["critic"], rtol=0, atol=0)
        self.assertTrue(brain.policy.parts(a1["actor"])["pump"].eq(0).all())
        self.assertTrue(brain.policy.parts(b1["actor"])["motor"].eq(0).all())
        self.assertGreater(a1["actor"].abs().max(), 0)
        self.assertGreater(b1["actor"].abs().max(), 0)
