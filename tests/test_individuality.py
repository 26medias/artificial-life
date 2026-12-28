import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from alife.experiments.archive import load, save
from alife.experiments.exchange_learning import GROUP, build
from alife.experiments.individuality import (
    Study,
    agreement,
    matching,
    populate,
    study,
)


class IndividualDifferenceTests(unittest.TestCase):
    def test_transplant_uses_distinct_source_individuals_in_each_shared_context(self):
        cfg = Study(worlds=2, slots=3, window=1)
        sim = build(slots=3)
        state = sim.start(6, seed=72)
        base = state.groups[GROUP].memory
        source = {}
        partners = {}
        for k in ("actor", "critic"):
            x = torch.arange(6, dtype=torch.float32).view(2, 3, 1)
            source[k] = x.expand(-1, -1, base[k].shape[-1]).clone()
            partners[k] = source[k] + 20
        assigned = populate(cfg, state, source, partners, pump=1).groups[GROUP].memory
        actor = sim.groups[GROUP].controller.policy.parts(assigned["actor"])
        torch.testing.assert_close(
            actor["motor"][:, 0, 0], torch.arange(6, dtype=torch.float32)
        )
        torch.testing.assert_close(
            actor["pump"][:, 0, 0], torch.tensor([1.0, 1.0, 1.0, 4.0, 4.0, 4.0])
        )
        for k in source:
            expected = torch.tensor([[21.0, 22.0]] * 3 + [[24.0, 25.0]] * 3)
            torch.testing.assert_close(assigned[k][:, 1:, 0], expected)
            self.assertFalse(base[k].any())
        self.assertFalse(assigned["experienced"].any())
        self.assertFalse(assigned["prediction"].any())
        self.assertFalse(assigned["actor_trace"].any())
        erased = populate(cfg, state, source, partners, erase=True).groups[GROUP].memory
        for k in source:
            self.assertFalse(erased[k][:, 0].any())
            torch.testing.assert_close(erased[k][:, 1:], assigned[k][:, 1:])
        with self.assertRaises(ValueError):
            populate(cfg, state, source, partners, erase=True, pump=1)
        with self.assertRaises(ValueError):
            populate(cfg, state, source, partners, pump=3)

    def test_within_world_agreement_ignores_shared_background(self):
        x = torch.tensor([[1.0, 2.0, 3.0], [81.0, 82.0, 83.0]])
        y = torch.tensor([[301.0, 302.0, 303.0], [1.0, 2.0, 3.0]])
        d, r = agreement(x, y)
        torch.testing.assert_close(d, torch.tensor([2 / 3, 2 / 3]))
        self.assertAlmostEqual(r, 1.0)
        self.assertAlmostEqual(agreement(x, -y)[1], -1.0)
        self.assertIsNone(agreement(x, torch.zeros_like(y))[1])

    def test_matching_cancels_every_motor_and_pump_main_effect(self):
        generator = torch.Generator().manual_seed(971)
        additive = torch.randn(7, 4, 1, generator=generator) + torch.randn(
            7, 1, 4, generator=generator
        )
        own, other = matching(additive)
        torch.testing.assert_close(own, other)
        paired = additive + torch.eye(4) * 2
        a, b = matching(paired)
        torch.testing.assert_close(a - b, torch.full((7,), 2.0))
        with self.assertRaises(ValueError):
            matching(additive[:, :, 1:])

    def test_study_replays_both_contexts_and_rejects_corruption(self):
        cfg = Study(worlds=3, slots=3, window=1)
        with TemporaryDirectory() as folder:
            path = Path(folder)
            result = study(path, "cpu", cfg=cfg)
            checked = study(path, "cpu", cfg=cfg, audit=True)
            self.assertEqual(result, checked)
            for key in ("injury", "moving", "food", "contacts"):
                self.assertAlmostEqual(
                    result["pairings"]["focal"][key]["effect"]["mean"], 0
                )
            archive = path / f"context-{cfg.contexts[1]}-factorial.json.gz"
            packet = load(archive)
            packet["results"]["focal"][0][0][1][0] += 0.02
            save(archive, packet)
            with self.assertRaises(ValueError):
                study(path, "cpu", cfg=cfg, audit=True)

    def test_no_input_population_or_seed_reuse(self):
        with self.assertRaises(ValueError):
            Study(sources=(31, 33, 35), contexts=(33, 36))
        with self.assertRaises(ValueError):
            Study(slots=1)
