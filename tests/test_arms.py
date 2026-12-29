"""Duplicating a command must not give the animal a new patch or contact."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from alife.experiments import arms as a
from alife.experiments import roaming as r
from alife.experiments.archive import load, save
from alife.habitats.roaming import mounted
from tools.arms_report import read


class ArmsTests(unittest.TestCase):
    def test_only_feeding_odds_are_scaled(self):
        p = torch.tensor(
            [[[0.3, 0.2, 0.1, 0.4]], [[0.2, 0, 0.8, 0]]], dtype=torch.float64
        )
        for m in [0.5, 2]:
            q = a.explicit(p, m)
            wait = p[..., 0]
            expected = wait / (wait + m * (1 - wait))
            torch.testing.assert_close(q[..., 0], expected)
            torch.testing.assert_close(
                q[..., 1:] / (1 - expected[..., None]),
                p[..., 1:] / (1 - wait[..., None]),
            )
        with self.assertRaises(ValueError):
            a.explicit(p, 3)

    @torch.inference_mode()
    def test_first_choices_match_physics_and_change_only_the_weight(self):
        model = r.h.create(a.FIT, 187103)
        events = {}
        for key in a.CONDITIONS:
            sim = a.engine(model, "limited_anchor", key)
            record = sim(sim.start(34, seed=335049)).records["bodies"]
            events[key] = record
        for base, other, scale in [("four", "double", 2), ("eight", "half", 0.5)]:
            for k, x in events[base].observations.items():
                self.assertTrue(torch.equal(x, events[other].observations[k]))
            p = events[base].signals["probability"]
            q = events[other].signals["probability"]
            torch.testing.assert_close(a.explicit(p, scale), q)
        self.assertTrue(
            torch.equal(
                events["four"].observations["sites"],
                events["eight"].observations["sites"][..., ::2, :],
            )
        )
        for slots in [[], [0, 0], [0, 8], [-1], [False]]:
            with self.assertRaises(ValueError):
                mounted(model, slots)

    def test_saved_actions_replay_every_life_and_detect_a_corrupted_record(self):
        seed = 187103
        cfg = r.Design(9, 1, 5, 335050)
        with TemporaryDirectory() as d:
            root = Path(d)
            data = a.subject(seed, root, cfg)
            self.assertEqual(len(read(seed, root, cfg)), 16)
            for mode in ["replay", "repeat"]:
                self.assertEqual(data, a.subject(seed, root, cfg, mode=mode))
            path = root / "traces" / f"{seed}.json.gz"
            corrupt = load(path)
            corrupt["cases"]["limited_anchor.double"]["batches"][0]["counts"][0][0] += 1
            save(path, corrupt)
            with self.assertRaises(ValueError):
                read(seed, root, cfg)
            with self.assertRaises(ValueError):
                a.subject(seed, root, cfg, mode="replay")
