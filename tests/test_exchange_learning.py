import unittest
from copy import deepcopy
from dataclasses import replace

import torch

from alife.core import RandomStream
from alife.experiments.evaluate_exchange import (
    QUANTITIES,
    Trial,
    collect,
    interventions,
    verify,
)
from alife.experiments.exchange_learning import (
    GROUP,
    Ecology,
    JointLearner,
    build,
    implant,
    probe,
)


class ExchangeLearningTests(unittest.TestCase):
    @torch.inference_mode()
    def test_no_preference_at_birth_and_private_consequences(self):
        sim = build(slots=3, debug=True)
        first = sim.start(4, seed=17)
        step = sim(first)
        record = step.records[GROUP]
        for k, n in (("pump", 3), ("motor", 9)):
            p = record.signals[k + "_probability"]
            torch.testing.assert_close(p, torch.full_like(p, 1 / n))
        self.assertFalse(step.state.groups[GROUP].memory["actor"].any())
        twin = step.state.clone()
        twin.groups[GROUP].body["energy"][0, 1] += 0.1
        a, b = (sim(s).state.groups[GROUP].memory["actor"] for s in (step.state, twin))
        parts = sim.groups[GROUP].controller.policy.parts(b - a)
        for channel in parts.values():
            self.assertTrue(channel[0, 1].any())
            self.assertEqual(int(channel.ne(0).any(-1).sum()), 1)

    @torch.inference_mode()
    def test_joint_readouts_are_invariant_to_feedback_when_frozen(self):
        sim = build(slots=3, learn=False)
        state = sim.start(2, seed=21)
        group = state.groups[GROUP]
        weights = torch.randn_like(group.memory["actor"])
        given = implant(state, weights)
        weights.fill_(0)
        self.assertTrue(given.groups[GROUP].memory["actor"].any())
        copy = given.clone()
        b = copy.groups[GROUP].body
        b["energy"] *= 0.5
        b["feedback"] += 1
        b["intake"] += 0.012
        b["last_touch"] += 0.7
        one, two = [sim(x).records[GROUP] for x in (given, copy)]
        torch.testing.assert_close(one.actions, two.actions, rtol=0, atol=0)
        for k in ("motor_probability", "pump_probability"):
            torch.testing.assert_close(one.signals[k], two.signals[k], rtol=0, atol=0)
        with self.assertRaises(ValueError):
            implant(state, weights[:, :1])

    @torch.inference_mode()
    def test_neighborhood_image_contacts_motion_and_scent_can_be_removed(self):
        sim = build(slots=2, debug=True)
        state = sim.start(1, seed=56)
        body = state.groups[GROUP].body
        body["position"][:] = torch.tensor([[1.0, 1.0], [1.2, 1.0]])
        body["velocity"][0, 1, 0] = 0.10
        state.fields["odor"][:] = 0.01
        obs = sim.groups[GROUP].sensor(state, GROUP, RandomStream(1, "cpu"))
        self.assertTrue(obs["touch"][0, 0, 0])
        full = JointLearner()
        reduced = JointLearner("no_image")
        image = full.features(obs)
        self.assertGreater(float(image[1][0, 0, -1]), 0)
        blank = {**obs}
        for key in ("touch", "present", "motion", "proximity"):
            blank[key] = torch.zeros_like(obs[key])
        torch.testing.assert_close(reduced.features(obs), full.features(blank))
        for case, key in (("no_touch", "touch"), ("no_odor", "odor")):
            clone = {**obs, key: torch.zeros_like(obs[key])}
            torch.testing.assert_close(
                JointLearner(case).features(obs), full.features(clone)
            )

    @torch.inference_mode()
    def test_probe_respects_angular_tying_and_distance(self):
        brain = JointLearner()
        weights = torch.zeros(1, 2, brain.policy.width)
        parts = brain.policy.parts(weights)
        # A known optical weight should favor an on-axis surface.
        parts["motor"][0, 0, 3] = 1.0
        # The last scalar encodes overlap, independent of bearing.
        parts["pump"][0, 0, 2 * brain.scalars - 1] = 3.0
        values = probe("intact", weights)
        self.assertGreater(values[0, 0, 0, 0].item(), 0.70)
        self.assertGreater(values[0, 0, 2, 2].item(), 0.0)
        self.assertAlmostEqual(values[0, 0, 3, 2].item(), 0.0, places=6)
        torch.testing.assert_close(values[0, 0, 1:, 0], torch.full((3,), 1 / 3))
        blind = probe("no_image", weights)
        torch.testing.assert_close(blind[:, 0], values[:, 1])

    def test_replay_intervenes_only_on_the_prespecified_bodies(self):
        tape = torch.arange(8 * 3 * 4).reshape(8, 3, 4)
        before = tape.clone()
        branches = interventions(tape)
        torch.testing.assert_close(branches["identity"], before)
        torch.testing.assert_close(
            branches["shift"][:, :, 0], before[:, :, 0].roll(2, 0)
        )
        for k in ("shift", "closed"):
            torch.testing.assert_close(branches[k][:, :, 1:], before[:, :, 1:])
        self.assertFalse(branches["closed"][:, :, 0].any())
        self.assertFalse(branches["all_closed"].any())
        torch.testing.assert_close(tape, before)

    def test_verify_rejects_altered_contact_cost_weights_and_replay(self):
        cfg = Trial(worlds=4, slots=3, window=2, fresh=8)
        results = collect(cfg, "intact", "cpu")
        verify(cfg, "intact", results)
        invalid = deepcopy(results)
        invalid["training"][0][0][QUANTITIES.index("spent")] += 0.01
        with self.assertRaises(ValueError):
            verify(cfg, "intact", invalid)
        invalid = deepcopy(results)
        invalid["weights"]["actor"][0][0][0] = 9
        with self.assertRaises(ValueError):
            verify(cfg, "intact", invalid)
        invalid = deepcopy(results)
        invalid["test"]["identity"]["focal"][0][0] = 0.15
        with self.assertRaises(ValueError):
            verify(cfg, "intact", invalid)

    def test_sealed_experience_keeps_the_pump_cost_and_restores_physics(self):
        cfg = Trial(worlds=5, window=2, fresh=12)
        profile, _ = verify(cfg, "sealed", collect(cfg, "sealed", "cpu"))
        self.assertEqual(sum(profile["training"]["extracted"]), 0)
        self.assertGreater(sum(profile["training"]["take"]), 0)
        self.assertGreater(profile["fresh"]["intact"]["world"]["extracted"], 0)
        with self.assertRaises(ValueError):
            replace(cfg, habitat=Ecology(initial=0.1))
        with self.assertRaises(ValueError):
            replace(cfg, test_seed=cfg.seed)

    @unittest.skipUnless(torch.cuda.is_available(), "needs CUDA")
    def test_same_replay_checks_on_cuda(self):
        cfg = Trial(worlds=32, slots=6, window=3, fresh=20)
        for case in ("intact", "no_image"):
            verify(cfg, case, collect(cfg, case, "cuda"))
