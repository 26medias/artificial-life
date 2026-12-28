import tempfile
import unittest
from copy import deepcopy
from pathlib import Path

import torch

from alife.experiments import trial_choice as tc


class ImposedTrial(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = tc.e.Course(
            worlds=16,
            pre=2,
            post=4,
            window=2,
            probe=1,
            settings=tc.e.b.Settings(duration=16),
        )
        cls.rule = tc.t.create(178044, "pool")
        with torch.no_grad():
            cls.rule.score.weight.fill_(1.0)
        cls.bank = tc.e.b.bank(tc.e.b.a.SEEDS[0])
        cls.data = tc.evaluate(cls.rule, cls.bank, 178045, cls.cfg)

    def test_first_experience_fixed_second_consumes_one_substitute(self):
        x = tc.inspect(self.data, self.rule, self.cfg)
        a, b, c = (
            torch.tensor(self.data[k]["history"])
            for k in ("trial", "substitute", "donor")
        )
        self.assertTrue(torch.equal(a[0], b[0]))
        self.assertTrue((a[0, :, 1] == 1).all())
        self.assertFalse(torch.equal(a[0, :, 2], c[0, :, 2]))
        self.assertFalse(torch.equal(a[1, :, 0], b[1, :, 0]))
        self.assertEqual(
            self.data["trial"]["pools"][0], self.data["substitute"]["pools"][0]
        )
        scale = self.cfg.settings.duration * self.cfg.settings.unit
        torch.testing.assert_close(b[1, :, 3], c[0, :, 2] / scale)
        torch.testing.assert_close(b[2:, :, 3], b[1:-1, :, 2] / scale)
        torch.testing.assert_close(a[1:, :, 3], a[:-1, :, 2] / scale)
        self.assertAlmostEqual(
            x["metrics"]["trial-substitute.p1"],
            float((a[1, :, 0] - b[1, :, 0]).mean()),
            places=6,
        )
        self.assertAlmostEqual(
            x["metrics"]["trial-substitute.late"],
            x["metrics"]["trial-substitute.total"],
        )

    def test_replay_rejects_changes_to_readings_and_pools(self):
        for key in ("free", "clear_pool", "clear_history", "substitute"):
            d = deepcopy(self.data)
            d[key]["history"][1][0][3] += 0.05
            with self.assertRaises(ValueError):
                tc.inspect(d, self.rule, self.cfg)
        d = deepcopy(self.data)
        d["trial"]["pools"][0][3] += 0.01
        with self.assertRaises(ValueError):
            tc.inspect(d, self.rule, self.cfg)

    def test_trial_archive(self):
        fit = tc.t.Fit(worlds=4, steps=4, batches=2)
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            seeds = tc.t.SEEDS[:1]
            tc.t.study(root, fit=fit, seeds=seeds, modes=["pool"])
            cfg = tc.e.Course(
                worlds=3,
                pre=1,
                post=2,
                window=1,
                probe=1,
                settings=tc.e.b.Settings(duration=2),
            )
            opts = {"root": root, "out": root, "seeds": seeds, "fit": fit, "cfg": cfg}
            data = tc.study(**opts)
            self.assertEqual(data, tc.study(**opts, reproduce=True))
            self.assertEqual(data, tc.study(**opts, audit=True))

    def test_only_six_pairs_after_both_development_pairs(self):
        data = tc.inspect(self.data, self.rule, self.cfg)
        rows = {s: deepcopy(data) for s in tc.t.SEEDS}
        for i, s in enumerate(tc.t.SEEDS):
            rows[s]["metrics"]["trial-substitute.p1"] = 1.0 if i < 2 else 0.0
        report = tc.summary(rows, repeats=16)
        self.assertEqual(report["means"]["trial-substitute.p1"], 0.0)
        self.assertEqual(report["intervals"]["units"], 6)

    def test_public_frames_match_the_first_measured_body(self):
        from alife.experiments.archive import load
        from examples import record_choice as rc

        panels = load(Path("docs/records") / rc.NAME)["panels"]
        path = rc.ROOT / "trial" / f"trial-{rc.FIT}.json.gz"
        raw = load(path)["results"]
        settings = tc.COURSE.settings
        unit = settings.duration * settings.unit
        for panel, key in zip(panels, ("trial", "substitute"), strict=True):
            history = raw[key]["history"]
            cumulative = 0.0
            for i, frame in enumerate(panel["frames"][:: settings.duration]):
                tick, metrics, bodies, _ = frame
                self.assertEqual(tick, (tc.COURSE.pre + i) * settings.duration)
                probability, choice, meal, reading = history[i][0]
                expected = [probability * 100, choice, reading * unit, cumulative]
                for x, y in zip(metrics, expected, strict=True):
                    self.assertAlmostEqual(x, y, delta=1e-5)
                if i:
                    self.assertAlmostEqual(
                        bodies[0][8], history[i - 1][0][2], delta=1e-5
                    )
                cumulative += meal
