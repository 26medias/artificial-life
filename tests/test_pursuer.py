import unittest
from dataclasses import replace
from pathlib import Path

import torch

from alife.experiments import evaluate_pursuer as stats
from alife.experiments import pursuer as p
from alife.experiments import replay_pursuit as replay
from alife.habitats.basin import Senses
from alife.neural.navigation import Navigation, Navigator


class ReactiveTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(831)
        self.config = p.Encounter(worlds=9, turn=0.5)
        self.brain = Navigator(Navigation())
        self.senses = Senses()

    @torch.inference_mode()
    def test_first_contact_is_physical_match_at_all_speeds(self):
        for speed in stats.SPEEDS:
            cfg = replace(self.config, speed=speed)
            sim = p.build(self.brain, self.senses, cfg, debug=True)
            state = p.expose(sim, cfg)
            a, b = state.groups[p.FOCAL], state.groups[p.OTHER]
            self.assertTrue(a.body["energy"].eq(2.5).all())
            self.assertTrue(b.body["energy"].eq(4.5).all())
            self.assertTrue(b.body["recovery"].eq(cfg.recovery).all())
            self.assertFalse(a.memory["occupied"].any())
            self.assertEqual(state.tick, p.FIRST + 1)
            torch.testing.assert_close(a.body["last_touch"], b.body["material"])

    @torch.inference_mode()
    def test_only_outcome_is_replaced_for_one_tick(self):
        cfg = self.config
        sim = p.build(self.brain, self.senses, cfg, debug=True)
        state = p.expose(sim, cfg)
        records = {}
        for report in p.REPORTS:
            p.phase(sim, state.tick, report)
            records[report] = sim(state)
            p.phase(sim, state.tick + 1, report)
            self.assertEqual(sim.groups[p.FOCAL].controller.report, "accurate")
        base = records["accurate"]
        for report, step in records.items():
            torch.testing.assert_close(
                base.records[p.FOCAL].observations, step.records[p.FOCAL].observations
            )
            torch.testing.assert_close(
                base.records[p.OTHER].actions, step.records[p.OTHER].actions
            )
            self.assertFalse(step.records[p.FOCAL].events["injury"].any())
            if report == "silent":
                self.assertFalse(step.state.groups[p.FOCAL].memory["occupied"].any())
            else:
                effect = step.state.groups[p.FOCAL].memory["effects"][..., 0, :]
                expected = state.groups[p.FOCAL].body["feedback"]
                torch.testing.assert_close(
                    effect, expected if report == "accurate" else expected.flip(-1)
                )
        again = p.follow(sim, cfg, state, "accurate")
        torch.testing.assert_close(
            again, p.follow(sim, cfg, state, "accurate"), atol=0, rtol=0
        )

    @torch.inference_mode()
    def test_impact_reading_even_when_first_pain_report_is_silent(self):
        cfg = replace(self.config, speed=0.125)
        sim = p.build(
            Navigator(Navigation(channels=8)),
            Senses(measure_speed=True, speed_zero=0.1, speed_scale=0.02),
            cfg,
        )
        state = p.expose(sim, cfg)
        p.phase(sim, state.tick, "silent")
        record = sim(state).records[p.FOCAL]
        torch.testing.assert_close(
            record.observations["last_touch"][..., -2],
            torch.full((cfg.worlds, 1), 1.25),
        )
        self.assertTrue(record.observations["last_touch"][..., -1].eq(1.0).all())

    def test_cross_first_report_with_identical_paths(self):
        cfg = replace(self.config, steps=48, worlds=6, speed=0.125)
        data = replay.cross(self.brain, self.senses, cfg)
        report = replay.measure(data, cfg)
        self.assertAlmostEqual(report["motion"] + report["retained"], report["total"])
        for record in data.values():
            outcomes = record["outcomes"]
            self.assertEqual(set(outcomes), set(replay.BRANCHES))
            self.assertEqual(len(record["path"]["commands"][0]), cfg.recovery)
            self.assertEqual(
                outcomes["accurate"]["approach"], outcomes["opposite"]["approach"]
            )
        data["opposite"]["path"]["commands"][0][0] = -1
        with self.assertRaisesRegex(ValueError, "recovery path"):
            replay.measure(data, cfg)

    def test_short_recovery_has_no_imputed_counterfactuals(self):
        cfg = replace(self.config, steps=43, worlds=5, recovery=6)
        data = replay.cross(self.brain, self.senses, cfg)
        report = replay.measure(data, cfg)
        self.assertNotIn("retained", report)
        for source, record in data.items():
            self.assertEqual(list(record["outcomes"]), [source])
        del data["accurate"]["outcomes"]["accurate"]
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            replay.measure(data, cfg)

    def test_forced_commands_cannot_broadcast_across_lives(self):
        cfg = self.config
        sim = p.build(self.brain, self.senses, cfg)
        state = p.expose(sim, cfg)
        for commands in (
            torch.zeros(cfg.recovery, 1, 1, dtype=torch.long),
            torch.zeros(cfg.recovery, cfg.worlds, 1),
            torch.full((cfg.recovery, cfg.worlds, 1), -1, dtype=torch.long),
        ):
            with self.assertRaisesRegex(ValueError, "forced movement"):
                p.follow(sim, cfg, state, "accurate", commands=commands)

    def test_reserve_bound_cooldown_and_deadline(self):
        model, senses = stats.policy(
            Path(__file__).resolve().parents[1] / "results", "appearance", 503
        )
        cfg = replace(self.config, worlds=7, speed=0.125)
        outcomes = p.test_branches(model, senses, cfg)
        for row in outcomes.values():
            ledger = {k: v.tolist() for k, v in row.items()}
            stats.measure(ledger, cfg)
            for name, value in (
                ("life", 0),
                ("reserve", 4.0),
                ("next", p.FIRST + 1),
                ("approach", 0.3),
            ):
                altered = {**ledger, name: [value] * cfg.worlds}
                with self.assertRaises(ValueError):
                    stats.measure(altered, cfg)


if __name__ == "__main__":
    unittest.main()
