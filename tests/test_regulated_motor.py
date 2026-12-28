import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import torch

from alife.core import Layout, RandomStream
from alife.experiments import consolidation as training
from alife.experiments import evaluate_consolidation as evaluation
from alife.experiments import learning_ecology as ecology
from alife.experiments import motor_learning as motor
from alife.experiments.archive import load, save
from alife.experiments.motor_course import Isolated, changes
from alife.experiments.regulated_motor import RegulatedLearner, Regulation
from alife.neural.consolidation import RetentionGate
from alife.neural.reinforcement import TraceRates

GROUP = motor.GROUP


class RegulatedMotorTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(1177)
        self.brain = RegulatedLearner()
        self.course = Isolated(motor.Habitat(), "cpu")

    def test_isolated_rollout_matches_physical_runtime_tick_by_tick(self):
        self.compare_physics("cpu")

    @unittest.skipUnless(torch.cuda.is_available(), "Requires CUDA")
    def test_isolated_cuda_rollout_matches_physical_runtime_tick_by_tick(self):
        self.compare_physics("cuda")

    @torch.inference_mode()
    def compare_physics(self, device):
        self.course = Isolated(motor.Habitat(), device)
        self.brain.to(device)
        tape, _ = self.course.batch(12, 40, 19, 4)
        turns = torch.zeros_like(tape.turns)
        turns[8, ::2] = 4
        turns[14, :, :] = 2
        turns[19, 1::3, :] = 6
        tape = replace(tape, turns=turns)
        sim = self.course.engine
        sim.groups[GROUP].controller = self.brain
        state = sim.start(12, seed=19_000_004)
        draws, actions, cost, readings = [], [], [], []
        for i in range(len(tape.turns)):
            mount = state.groups[GROUP].body["mount"]
            state = motor.transplant(state, mount=(mount + tape.turns[i]) % 8)
            draws.append(
                RandomStream(
                    state.seed,
                    state.device,
                    "step",
                    str(i),
                    "populations",
                    GROUP,
                    "controller",
                ).uniform(*mount.shape)
            )
            step = sim(state)
            state = step.state
            rec = step.records[GROUP]
            actions.append(rec.actions["motor"])
            cost.append(rec.events["food"] - rec.events["spent"])
            readings.append(rec.signals)
        actual = self.course.run(self.brain, tape, torch.stack(draws))
        pop = state.groups[GROUP]
        pairs = [
            (actual.net, torch.stack(cost)),
            (actual.motor, torch.stack(actions)),
            (actual.position, pop.body["position"]),
            (actual.stock, state.fields["stock"]),
            (actual.energy, pop.body["energy"]),
            (actual.memory, pop.memory),
        ]
        for k, v in actual.signals.items():
            pairs.append((v, torch.stack([r[k] for r in readings])))
        for a, b in pairs:
            torch.testing.assert_close(a, b, rtol=0, atol=0)

    @torch.inference_mode()
    def test_fixed_retention_removes_all_action_paths_from_the_regulator(self):
        layout = Layout(16, 1, torch.device("cpu"))
        plain = motor.IntakeLearner(TraceRates(retention=0.99))
        memory = plain.initial(layout, {})
        gated = self.brain.initial(layout, {})
        for tick in range(18):
            obs = {"local": torch.rand(16, 1, 9, 1) * 0.12, "energy": torch.rand(16, 1)}
            common = RandomStream(900 + tick, "cpu")
            a = plain(obs, memory, {}, common)
            b = self.brain.step(
                obs,
                gated,
                RandomStream(900 + tick, "cpu").uniform(16, 1),
                override=layout.full(0.99),
            )
            torch.testing.assert_close(a.actions, b.actions)
            for k, v in a.memory.items():
                torch.testing.assert_close(v, b.memory[k])
            memory, gated = a.memory, b.memory
        self.assertTrue(gated["pool"].any())

    def test_a_future_turn_is_never_seen_early(self):
        tape, draws = self.course.batch(16, 15, 1, 3)
        turns = torch.zeros_like(tape.turns)
        a = self.course.run(self.brain, replace(tape, turns=turns), draws)
        turns = turns.clone()
        turns[6] = 4
        b = self.course.run(self.brain, replace(tape, turns=turns), draws)
        torch.testing.assert_close(a.motor[:7], b.motor[:7])
        for key in a.signals:
            torch.testing.assert_close(a.signals[key][:7], b.signals[key][:7])
        self.assertFalse(torch.equal(a.net[6], b.net[6]))

    def test_action_likelihood_provides_a_learning_signal_to_the_gate(self):
        tape, draws = self.course.batch(16, 24, 23, 4)
        h = self.course.run(self.brain, tape, draws, training=True)
        self.assertFalse(h.net.requires_grad)
        self.assertFalse(h.motor.requires_grad)
        loss = -(h.signals["log_prob"] * h.net).mean()
        loss.backward()
        for param in (
            self.brain.gate.codec[0].weight,
            self.brain.gate.modulation.readout.weight,
            self.brain.gate.modulation.regulator.network[0].weight,
        ):
            self.assertTrue(param.grad.isfinite().all())
            self.assertTrue(param.grad.abs().sum() > 0)
        self.assertIsNone(self.brain.baseline[0].weight.grad)
        self.assertIsNone(self.brain.gate.codec[2].weight.grad)

    @torch.inference_mode()
    def test_new_body_in_a_crowded_field_has_no_parental_weights_or_pool(self):
        cfg = ecology.Community(worlds=4, slots=4, initial=3.8, maturity=1)
        sim = ecology.build(cfg, 0.1, debug=True)
        sim.groups[GROUP].controller = self.brain
        state = sim.start(4, seed=41)
        state.groups[GROUP].body["lifespan"][:, 0] = 5
        for _ in range(5):
            step = sim(state)
            state = step.state
        born = step.records[GROUP].newborn
        self.assertTrue(born.any())
        m = state.groups[GROUP].memory
        self.assertTrue(m["pool"][~born].any())
        self.assertTrue(m["actor"][~born].any())
        for v in m.values():
            self.assertFalse(v[born].any())

    def test_bounds_and_unfunded_lifetimes(self):
        with self.assertRaises(ValueError):
            self.course.batch(5, 840, 1, 1)
        with self.assertRaises(ValueError):
            RetentionGate(15, 3, 4, "leaky", maximum_decay=2)
        layout = Layout(8, 2, torch.device("cpu"))
        offsets = changes(RandomStream(376, "cpu"), layout, 48)
        self.assertFalse(offsets[0].any())
        for kind in ("leaky", "direct", "fitted"):
            brain = RegulatedLearner(Regulation(kind))
            initial = brain.initial(layout, {})
            keep, _, _ = brain.gate(layout.zeros(brain.width), initial)
            self.assertTrue(((keep >= 0.75) & (keep <= 1)).all())
            with self.assertRaises(ValueError):
                brain.gate(
                    layout.zeros(brain.width), initial, override=torch.ones(1, 1)
                )

    def test_records_replay_and_intervention_targets(self):
        test = evaluation.Test(worlds=8, window=3, response=4)
        cases = evaluation.plans(test, "cpu")
        records = evaluation.measurements(self.brain, cases, test)
        report = evaluation.reduce(records, test, detailed=True)
        self.assertEqual(len(report["turned"]["windows"]), 8)
        self.assertEqual(
            records["turned-no-all"]["retention"], records["stable-no-all"]["retention"]
        )
        records["wrong_turned"]["retention"][0] = 0.75
        with self.assertRaises(ValueError):
            evaluation.reduce(records, test, detailed=True)

    def test_archived_regulator_preserves_parameters_and_constant_buffers(self):
        cfg = training.Fit(batches=2, worlds=5, steps=10)
        brain, info = training.train("leaky", 141, cfg, "cpu")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "weights.json.gz"
            training.write(path, brain, info)
            restored, meta = training.read(path, expected=("leaky", 141, cfg))
            self.assertEqual(meta, info)
            torch.testing.assert_close(
                restored.state_dict(), brain.state_dict(), rtol=0, atol=0
            )
            with self.assertRaises(ValueError):
                training.read(path, expected=("direct", 141, cfg))
            data = load(path)
            data["weights"]["gate.modulation.readout.bias"] = [1.0, 2.0]
            save(path, data)
            with self.assertRaises(ValueError):
                training.read(path)
