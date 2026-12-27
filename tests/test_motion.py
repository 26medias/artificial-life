import unittest
from dataclasses import replace

import torch

from alife.core import Layout, RandomStream
from alife.experiments.approach import Probe
from alife.experiments.conflict import (
    MATERIAL,
    MOTION,
    POSITIVE,
    READOUTS,
    SIGNS,
    SPEEDS,
    TESTS,
    Conflict,
    diagnostic,
    factorial,
)
from alife.experiments.evaluate_motion import ReversedReading, axes, intervention
from alife.experiments.motion import DESIGNS
from alife.habitats.encounters import Passage, build, motion_channels, plan
from alife.learning.encounters import Course, Stimuli
from alife.neural.navigation import Navigation, Navigator

CPU = torch.device("cpu")


class MotionSense(unittest.TestCase):
    def test_contingency_changes_only_hidden_effects(self):
        n = 512
        rows = {
            k: plan(cfg, Layout(n, 1, CPU), RandomStream(451, CPU))
            for k, cfg in DESIGNS.items()
        }
        for k, v in rows["optical"].items():
            if k != "plan.good":
                for other in rows.values():
                    self.assertTrue(torch.equal(v, other[k]))
        fast = rows["optical"]["plan.velocity"].norm(dim=-1) > 0.105
        positive = {k: v["plan.good"] for k, v in rows.items()}
        relation = positive["coupled"] == fast
        self.assertTrue((relation == relation[:, :1]).all())
        self.assertAlmostEqual(relation.float().mean().item(), 0.5, delta=0.08)
        self.assertTrue(torch.equal(positive["coupled"], positive["optical"]))
        self.assertTrue(torch.equal(positive["coupled"], positive["calibrated"]))
        for k in ("calibrated", "material"):
            match = (positive["variable"] == positive[k]).all(1)
            self.assertAlmostEqual(match.float().mean().item(), 0.5, delta=0.08)
        for kwargs in (
            {"motion_probability": 2.0},
            {"motion_probability": 0.5, "unpredictable": True},
            {"speed_scale": 0},
        ):
            with self.assertRaises(ValueError):
                Passage(**kwargs)

    def test_speed_basis_removes_own_motion_and_masks_empty_rays(self):
        x = torch.full((1, 3, 6), 0.3)
        self_velocity = torch.tensor([[[0.04, -0.05]]])
        raw = torch.tensor([[[0.0, -0.085], [0.125, 0.0], [0.0, 0.0]]])
        valid = torch.tensor([[True, True, False]])
        for cfg in (DESIGNS["coupled"], DESIGNS["calibrated"]):
            observed = motion_channels(
                cfg, x, raw - self_velocity, self_velocity, valid
            )
            stationary = motion_channels(
                cfg, x, raw, torch.zeros_like(self_velocity), valid
            )
            torch.testing.assert_close(observed, stationary, atol=1e-6, rtol=0)
            torch.testing.assert_close(
                observed[:, :2, -2] * cfg.speed_scale + cfg.speed_zero,
                torch.tensor([[0.085, 0.125]]),
            )
            self.assertFalse(observed[:, 2, -2:].any())

    @torch.no_grad()
    def test_relative_impact_is_the_velocity_that_caused_contact(self):
        cfg = replace(
            DESIGNS["calibrated"], offset=0.0, surfaces=1, period=24, steps=24
        )
        layout = Layout(32, 1, CPU)
        data = Stimuli(plan(cfg, layout, RandomStream(71, CPU)))
        course = Course(cfg, CPU)
        f, b = course.initial(data)
        f["surfaces.position"] = b["position"] + torch.tensor([0.21, 0.0])
        f["surfaces.velocity"] = torch.tensor([-0.125, 0.0]).expand(32, 1, 2)
        f, b, event = course.advance(
            f, b, {"motor": layout.full(1, dtype=torch.long)}, 0
        )
        self.assertTrue(event["touch"].sum(-1).eq(1).all())
        torch.testing.assert_close(b["impact"][..., 0], layout.full(-0.19))
        obs = course.eye.observe(f, b)
        torch.testing.assert_close(obs["last_touch"][..., -2], layout.full(1.25))
        f, b, _ = course.advance(f, b, {"motor": layout.full(0, dtype=torch.long)}, 1)
        self.assertFalse(b["impact"].any())
        self.assertFalse(course.eye.observe(f, b)["last_touch"].any())

    @torch.no_grad()
    def test_fast_path_matches_engine_for_shared_kinematics(self):
        for name in ("coupled", "variable"):
            cfg = replace(DESIGNS[name], steps=24)
            model = Navigator(Navigation(channels=cfg.feature_width), greedy=True)
            sim = build(cfg, model, debug=True)
            state = sim.start(8, seed=245)
            layout = Layout(8, 1, CPU)
            data = Stimuli(
                plan(cfg, layout, RandomStream(245, CPU, "initial", "habitat"))
            )
            run = Course(cfg, CPU).run(model, data)
            for i in range(cfg.steps):
                step = sim(state)
                state = step.state
                torch.testing.assert_close(
                    step.records["subject"].events["touch"], run.contacts[i]
                )
            torch.testing.assert_close(run.body, state.groups["subject"].body)
            torch.testing.assert_close(run.memory, state.groups["subject"].memory)


class RuleDiscrimination(unittest.TestCase):
    def test_equal_timing_despite_different_speed(self):
        cfg = DESIGNS["calibrated"]
        m = Navigator(Navigation(channels=cfg.feature_width))
        for speed in SPEEDS.values():
            probe = Probe(32, CPU, receptor=cfg, conditioning_speed=speed)
            s = probe.histories(m, delays=(0, 8))
            self.assertTrue(s[0].body["feedback"].sum(-1).eq(1).all())
            self.assertFalse(s[8].body["feedback"].any())

    @torch.no_grad()
    def test_matched_history_and_held_out_pairs(self):
        self.assertEqual(sorted(MOTION), sorted(MATERIAL))
        self.assertEqual(len(set(MOTION)), 6)
        for (a, _), (_, s), positive in zip(MATERIAL, MOTION, POSITIVE, strict=True):
            self.assertEqual(a in ("A", "C"), positive)
            self.assertEqual(s == "fast", positive)
        self.assertEqual(sum(c.familiar for c in TESTS), 2)
        cfg = DESIGNS["calibrated"]
        p = Conflict(12, CPU, receptor=cfg)
        m = Navigator(Navigation(channels=cfg.feature_width))
        for polarity in SIGNS:
            history = p.learn(m, polarity)
            self.assertEqual(history.tick, 44)
            for key, x in history.body.items():
                torch.testing.assert_close(x[:12], x[12:], msg=key)
            for cue in TESTS:
                image = p.course.eye.observe(p.returning(history, cue), history.body)
                for key, x in image.items():
                    torch.testing.assert_close(x[:12], x[12:], msg=key)
        test = diagnostic(factorial(p, m, intervention="reset"))
        for values in test.values():
            self.assertFalse(values["conflict"].any())
            torch.testing.assert_close(
                values["familiar"], torch.zeros(12), atol=1e-6, rtol=0.0
            )

    def test_ideal_interpretation_and_fixed_rules(self):
        for read_mode in ("infer", "always_motion", "always_material"):
            pairs = {}
            for polarity in SIGNS:
                for cue in TESTS:
                    material = (cue.material == "A") == (polarity == "positive")
                    motion = (cue.speed == "fast") == (polarity == "positive")
                    results = {
                        "infer": [material, motion],
                        "always_motion": [motion, motion],
                        "always_material": [material, material],
                    }[read_mode]
                    pairs[polarity, cue] = {
                        k: torch.tensor(results).float()[:, None] for k in READOUTS
                    }
            metrics = diagnostic(pairs)["contact"]
            self.assertTrue(metrics["familiar"].eq(1).all())
            self.assertTrue(metrics["conflict"].eq(float(read_mode == "infer")).all())


class SpeedControls(unittest.TestCase):
    def test_motion_and_appearance_are_separate_axes(self):
        cases = {}
        for a in SPEEDS:
            for b in SPEEDS:
                for identity in ("novel", "familiar"):
                    x = torch.tensor([float(a == b), float(a != b)])[:, None]
                    y = torch.tensor(
                        [float(identity == "familiar"), float(identity == "novel")]
                    )[:, None]
                    cases[a, b, identity] = {"response": x, "cue": y}
        result = axes(cases)
        self.assertEqual(result["response"]["speed"].item(), 1.0)
        self.assertEqual(result["response"]["appearance"].item(), 0.0)
        self.assertEqual(result["cue"]["speed"].item(), 0.0)
        self.assertEqual(result["cue"]["appearance"].item(), 1.0)

    def test_reverse_sensor_preserves_every_other_measurement(self):
        for cfg in (DESIGNS["calibrated"], DESIGNS["coupled"]):
            p = Probe(8, CPU, receptor=cfg, conditioning_speed=0.085)
            m = Navigator(Navigation(channels=cfg.feature_width))
            default = p.course.eye
            f, b = p.course.initial(p.data)
            ordinary = default.observe(f, b)
            visual = ReversedReading(p.cfg, "reverse_visual").observe(f, b)
            valid = visual["present"]
            self.assertTrue(valid.any())
            for key, x in ordinary.items():
                if key != "spectrum":
                    torch.testing.assert_close(visual[key], x)
                    continue
                torch.testing.assert_close(visual[key][..., :-2], x[..., :-2])
                self.assertFalse(visual[key][~valid].any())
                values = visual[key][..., -2][valid] * cfg.speed_scale + cfg.speed_zero
                torch.testing.assert_close(values, torch.full_like(values, 0.125))
            h = p.histories(m, delays=(0,))[0]
            impact = ReversedReading(p.cfg, "reverse_impact").observe(h.fields, h.body)
            v = impact["last_touch"][..., -2] * cfg.speed_scale + cfg.speed_zero
            torch.testing.assert_close(v, torch.full_like(v, 0.125))
            intervention(p, m, "slow", "reverse_impact")
            self.assertIs(default, p.course.eye)
