import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch

from alife.analysis import returning as probe
from alife.analysis import risk as archive
from alife.core import Layout
from alife.experiments import evaluate_risk as e
from alife.learning.risk import Course
from alife.neural.risk import AppraisedMotion, RiskSpec

SCENE = replace(e.r.SCENE, steps=12, rays=24)
LAW = e.r.LAW
SEED = 197004


def model(mode="buffered"):
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(SEED)
        return AppraisedMotion(e.r.looming.create(SEED), RiskSpec(rays=24), mode=mode)


class Return(unittest.TestCase):
    def setUp(self):
        self.layout = Layout(12, 1, torch.device("cpu"))
        self.brain = model()
        self.course = Course(probe.arena(SCENE), LAW)

    @torch.inference_mode()
    def test_two_histories_same_scene_and_one_memory(self):
        prior = []
        for injured, novel in ((False, False), (True, False), (True, True)):
            state, draws = probe.condition(
                self.course,
                self.brain,
                self.layout,
                SEED,
                1,
                injured=injured,
                novel=novel,
            )
            self.assertTrue(state.memory["effects"][..., 0, 0].eq(1).all())
            self.assertTrue(state.memory["effects"][..., 0, 1].eq(int(injured)).all())
            self.assertFalse(state.memory["panoramas"].any())
            obs = self.course.eye.observe(state.fields, state.body)
            prior.append((state, obs, draws))
        for _, obs, draws in prior[1:]:
            torch.testing.assert_close(obs, prior[0][1], atol=0, rtol=0)
            self.assertTrue(torch.equal(draws, prior[0][2]))
        self.assertTrue(
            torch.equal(prior[0][0].memory["keys"], prior[1][0].memory["keys"])
        )
        self.assertFalse(
            torch.equal(prior[0][0].memory["keys"], prior[2][0].memory["keys"])
        )

    @torch.inference_mode()
    def test_rest_means_certain_contact_and_harm_only_kills_a_frail_body(self):
        state, _ = probe.condition(self.course, self.brain, self.layout, SEED, 0)
        wait = self.layout.zeros(dtype=torch.long).expand(8, *self.layout.shape)
        for need, reserves in probe.NEEDS.items():
            branch = probe.with_stores(state, reserves)
            end, history = self.course.segment(self.brain, branch, 8, forced=wait)
            self.assertTrue(history["food"].sum(0).eq(LAW.food).all())
            self.assertTrue(end.alive.eq(need == "hungry").all())
        self.assertEqual(state.tick, 8)
        self.assertTrue(state.alive.all())

    def test_observer_detects_an_impossible_balance_and_premature_action(self):
        layout = Layout(3, 1, torch.device("cpu"))
        raw = e.sample(self.brain, SCENE, LAW, layout, SEED, 0)
        score = e.inspect(raw, "buffered", SCENE, LAW, 3)
        self.assertEqual(score["familiar.no_need.interaction"], 0)
        changed = raw["free"].copy()
        for name in ("no_recall", "intact"):
            encoded = archive.decode(changed[name], torch.Size((SCENE.steps, 3, 6)))
            column = 0 if name == "no_recall" else 4
            encoded[0, 0, column] = (encoded[0, 0, column] + 1) % 9
            bad = {**raw, "free": {**changed, name: archive.encode(encoded)}}
            with self.assertRaises(ValueError):
                e.inspect(bad, "buffered", SCENE, LAW, 3)
        with self.assertRaises(ValueError):
            archive.encode(torch.tensor([256.0, 4.0]))

    def test_blind_replicas_match_through_contact_and_keep_all_lives(self):
        raw = e.sample(model("unfelt"), SCENE, LAW, self.layout, SEED, 0)
        report = e.inspect(raw, "unfelt", SCENE, LAW, self.layout.worlds)
        for setting in e.RETURN:
            self.assertEqual(report[f"familiar.{setting}.interaction"], 0)
        self.assertEqual(report["free.intact-no_need.lifetime"], 0)
        self.assertEqual(
            sum(
                report["free.intact." + k]
                for k in ("starved", "injured", "both", "survived")
            ),
            12,
        )

    def test_roundtrip_guards_the_source(self):
        with (
            TemporaryDirectory() as folder,
            patch.object(e.r, "read", return_value=self.brain),
        ):
            root = Path(folder)
            seed = e.r.SEEDS[0]
            path = root / f"buffered-{seed}.json.gz"
            e.save(path, {"example": seed})
            opts = {
                "out": root / "data",
                "policies": root,
                "mode": "buffered",
                "seed": seed,
                "scene": SCENE,
                "design": e.Design(4, 1),
            }
            result = e.trial(**opts)
            self.assertEqual(e.trial(**opts, audit=True), result)
            self.assertEqual(e.trial(**opts, reproduce=True), result)
            grouped = e.contrasts(dict.fromkeys(e.r.MODES, result))
            self.assertIn(e.MAIN, grouped)
            e.save(path, {"changed": seed})
            with self.assertRaises(ValueError):
                e.trial(**opts, audit=True)

    @unittest.skipUnless(torch.cuda.is_available(), "GPU approach trajectories")
    def test_gpu_records_keep_controlled_and_free_balances(self):
        layout = Layout(12, 1, torch.device("cuda"))
        raw = e.sample(self.brain.cuda(), SCENE, LAW, layout, SEED, 1)
        report = e.inspect(raw, "buffered", SCENE, LAW, layout.worlds)
        self.assertEqual(report["familiar.no_need.interaction"], 0)
