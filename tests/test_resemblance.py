import unittest
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from alife.core import RandomStream
from alife.experiments import resemblance as m
from alife.experiments import select_resemblance as evo
from alife.experiments.archive import load, save
from alife.learning.encounters import Course
from alife.neural.navigation import Navigation, Navigator


def observer(device="cpu"):
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(18)
        return Navigator(Navigation()).eval().to(device)


class AppearanceTests(unittest.TestCase):
    def setUp(self):
        self.c = m.Design(members=5, populations=3, generations=3, seed=901)

    def test_mutation_and_parent_choice_see_no_reference(self):
        c = self.c
        genome, genes, background, base = m.foundation(c, 0)
        hit = torch.tensor([[True, False, False, False, False]] * c.populations)
        next_gen, ids = m.breed(genome, genes, c, base.fork("1"), hit)
        rotated = {k: v.roll(1, 1) for k, v in genes.items()}
        _, ids2 = m.breed(genome, rotated, c, base.fork("1"), hit)
        self.assertTrue(torch.equal(ids, ids2))
        self.assertFalse(torch.equal(genes["visible"], genes["hidden"]))
        for k, v in next_gen.items():
            torch.testing.assert_close(
                v.norm(dim=-1), torch.ones_like(hit, dtype=v.dtype)
            )
            self.assertFalse(torch.equal(genes[k], v))
        self.assertEqual(background.shape, (c.populations, 1, m.CHANNELS))
        self.assertFalse(
            torch.equal(m.reference(background, base, "changing"), background)
        )

    def inputs(self, device="cpu", *, key="paired", reset=False, harmful=False):
        c = self.c
        _, genes, ref, _ = m.foundation(c, 0)
        skin = genes["visible"].flatten(0, 1)
        target = ref.expand_as(genes["visible"]).flatten(0, 1)
        rng = RandomStream(17, device, key)
        return m.schedule(c.passage(), rng, target, skin, reset=reset, harmful=harmful)

    @torch.inference_mode()
    def test_agreement_with_ordinary_encounter_engine(self):
        c = self.c
        brain = observer()
        course = Course(c.passage(), "cpu")
        for harmful in (False, True):
            x, d = self.inputs(harmful=harmful)
            actual = m.encounter(brain, course, x, d)
            history = course.run(brain, x, d)
            k = c.period * 2
            torch.testing.assert_close(actual[:, :2], history.contacts[:k, :, 0].sum(0))
            torch.testing.assert_close(
                actual[:, 2], history.contacts[k:, :, 0, 1].sum(0)
            )
            self.assertTrue((actual[:, 3].abs() <= 1.00001).all())
            self.assertFalse(actual[:, int(not harmful)].any())
            self.assertFalse(history.contacts[k:, ..., 0].any())

    @torch.inference_mode()
    def test_erasure_preserves_movement_and_changes_only_the_final_experience(self):
        cfg = self.c.passage()
        x, d = self.inputs()
        r, dr = self.inputs(reset=True)
        self.assertTrue(torch.equal(d, dr))
        for k in x.fields.keys() - {"plan.clear"}:
            self.assertTrue(torch.equal(x.fields[k], r.fields[k]))
        assay = m.Assay(observer(), cfg, "cpu")
        a, b = assay.run(x, d), assay.run(r, dr)
        torch.testing.assert_close(a[:, :2], b[:, :2])
        self.assertFalse(torch.equal(a[:, 3], b[:, 3]))
        fields, body = assay.course.initial(x)
        body["velocity"].fill_(0.03)
        body["last_touch"].fill_(1)
        body["feedback"].fill_(1)
        c = r.fields["plan.clear"].clone()
        c[0] = False
        memory = {"cells": torch.ones(len(c), 1, 5)}
        new, blank = m.forget(c, body, memory)
        for k in ("feedback", "last_touch"):
            self.assertTrue(new[k][0].eq(1).all())
            self.assertFalse(new[k][1:].any())
        for k in body.keys() - {"feedback", "last_touch"}:
            self.assertIs(body[k], new[k])
        self.assertFalse(blank["cells"][1:].any())
        self.assertTrue(blank["cells"][0].eq(1).all())

    def test_recover_every_generation_and_detect_corruption(self):
        c = replace(self.c, period=10)
        assay = m.Assay(observer(), c.passage(), "cpu")
        with TemporaryDirectory() as temp:
            args = (c, 0, "stable", "model", Path(temp), assay)
            result = evo.selection(*args, resume=False, audit=False)
            replay = evo.selection(*args, resume=False, audit=True)
            self.assertEqual(result, replay)
            file = Path(temp) / "stable-503.json.gz"
            packet = load(file)
            for key in ("events", "descendants", "history"):
                wrong = deepcopy(packet)
                if key == "events":
                    wrong["data"][key][1]["hit"][0][0] = 3
                elif key == "history":
                    wrong["data"][key][1]["visible"] += 0.1
                else:
                    wrong["data"][key]["hidden"][0][0][0] = 2
                save(file, wrong)
                with self.assertRaises(ValueError):
                    evo.selection(*args, resume=False, audit=True)
            neutral = evo.lifecycle(c, 0, "neutral")
            duplicate = evo.lifecycle(c, 0, "neutral", recorded=[])
            self.assertEqual(neutral, duplicate)
            # Both traits share the same random genetic history at birth.
            self.assertEqual(neutral["history"][0], result["history"][0])

    @unittest.skipUnless(torch.cuda.is_available(), "Requires CUDA")
    def test_capture_and_replay_with_fresh_draws_and_changed_conditions(self):
        device = "cuda"
        brain = observer(device)
        warm = m.Assay(brain, self.c.passage(), device, graph=True)
        for i in range(7):
            packet = self.inputs(device, key=str(i), reset=i == 4, harmful=i == 5)
            plain = m.Assay(brain, self.c.passage(), device)
            torch.testing.assert_close(
                warm.run(*packet), plain.run(*packet), atol=0, rtol=0
            )
