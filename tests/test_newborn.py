import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch

from alife.analysis import newborn as a
from alife.analysis.measurements import decode, encode
from alife.experiments import disposition as d
from alife.experiments import evaluate_disposition as e
from alife.neural.disposition import Disposition
from tests.test_risk import model

DESIGN = d.n.Design(3, 2, 4, (8, 16), 8)
SEED = 267511


class Newborns(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.scene = a.probe.arena(d.n.r.SCENE)
        cls.brain = model()
        _, cls.history = d.draw(cls.brain, SEED, d.condition("stable", DESIGN), DESIGN)
        cls.args = cls.history, cls.scene, d.h.LAW, SEED
        cls.cases = a.schedule(*cls.args, repeats=1)
        cls.data = a.sample(cls.brain, *cls.args, repeats=1)
        cls.shape = torch.Size((3, 3, 2, 8, *cls.cases.shape))

    def test_every_material_receives_the_same_approach_and_motor_draws(self):
        cases = self.cases
        for key in ("origin", "offset", "velocity", "reserves"):
            values = cases.fields["plan." + key].unflatten(0, (-1, 4))
            self.assertTrue(torch.equal(values, values[:, :1].expand_as(values)), key)
        values = cases.draws.unflatten(1, (-1, 4))
        self.assertTrue(torch.equal(values, values[:, :, :1].expand_as(values)))
        optical = cases.fields["plan.material"]
        tactile = cases.fields["plan.touch"]
        noise = (optical - tactile).unflatten(0, (-1, 4))
        torch.testing.assert_close(
            noise, noise[:, :1].expand_as(noise), atol=1e-7, rtol=0
        )
        self.assertTrue(torch.equal(tactile[:, 0], tactile[:, 1]))
        self.assertFalse(torch.equal(tactile[::4, 0], tactile[1::4, 0]))

    @torch.inference_mode()
    def test_personal_experience_does_not_change_present_measurements(self):
        cases = self.cases
        course = a.Course(self.scene, d.h.LAW)
        data, _ = cases.batch(0, cases.count, "cpu")
        links = torch.full((cases.count, 1, 3, 6), 0.25)
        brain = Disposition(self.brain, fixed=links)
        obs, states = {}, {}
        for past in a.PAST:
            state = a.prepare(course, brain, data, past)
            states[past] = state = a.probe.with_stores(state, a.probe.NEEDS["frail"])
            obs[past] = course.eye.observe(state.fields, state.body)
        for key in states["new"].memory:
            self.assertFalse(states["new"].memory[key].any(), key)
        for key in ("meal", "injury"):
            torch.testing.assert_close(obs["new"], obs[key], atol=0, rtol=0)
            memory = states[key].memory
            self.assertTrue(memory["occupied"].sum(-1).eq(1).all())
            self.assertTrue(memory["effects"][..., 0, 0].eq(1).all())
            self.assertTrue(memory["effects"][..., 0, 1].eq(int(key == "injury")).all())
        self.assertTrue(torch.equal(links, brain.fixed))

    def test_hidden_assignment_cannot_change_choices_through_first_contact(self):
        other = replace(self.history, labels=~self.history.labels)
        measured = a.sample(self.brain, other, *self.args[1:], repeats=1)
        self.assertEqual(measured, self.data)
        hit = a.decisions(measured, *self.args, repeats=1)
        key = "connections.new.frail.gap"
        self.assertAlmostEqual(
            a.measures(hit, self.history)[key][0], -a.measures(hit, other)[key][0]
        )

    def test_independent_motion_audit_rejects_an_early_contact(self):
        hit = a.decisions(self.data, *self.args, repeats=1)
        self.assertTrue(hit.any())
        self.assertEqual(hit.shape, (3, 3, 2, 3, 4, 1, 4))
        data = decode(self.data, self.shape)
        self.assertTrue((data[:, :, :, 0] > 0).any())
        # Replace a whole trajectory with a syntactically valid but physically
        # impossible immediate contact.
        index = data[0, 0, 0, 0].nonzero()[0].tolist()
        trajectory = (0, 0, 0, slice(None), *index)
        data[trajectory] = 0
        data[trajectory][0] = 11
        with self.assertRaisesRegex(ValueError, "movement"):
            a.decisions(encode(data), *self.args, repeats=1)
        data[trajectory][1] = 1
        with self.assertRaisesRegex(ValueError, "command"):
            a.decisions(encode(data), *self.args, repeats=1)

    def test_world_weighting_and_conditional_extinction(self):
        class Donors:
            labels = torch.tensor([[True, True, False, False]]).expand(3, -1)

            def __init__(self):
                self.present = torch.tensor(
                    [[True, True], [True, False], [False, False]]
                )

            def donors(self):
                return self.present, {}

        donor = Donors()
        hit = torch.zeros(3, 3, 2, 3, 2, 2, 4, dtype=torch.bool)
        # Two bodies have gap 1. Another world has one donor with gap -.5.
        hit[0, 0, 0, 0, :, :, :2] = True
        hit[0, 0, 0, 1, 0, :, 3] = True
        m = a.measures(hit, donor)
        self.assertAlmostEqual(m[e.MAIN][0], 1 / 6)
        self.assertAlmostEqual(m["conditional." + e.MAIN][0], 0.25)
        hit[0, 1, 0, 0, :, :, :] = True
        hit[0, 2, 0, 0, :, :, :] = False
        m = a.measures(hit, donor)
        self.assertAlmostEqual(m["connections.agrees.frail.gap"][0], 1 / 3)
        self.assertAlmostEqual(m["connections.conflicts.frail.gap"][0], -1 / 3)
        donor.present.zero_()
        with self.assertRaises(ValueError):
            a.measures(hit, donor)
        m = a.measures(hit.zero_(), donor)
        self.assertEqual(m[e.MAIN], [0.0])
        self.assertIsNone(m["conditional." + e.MAIN])
        self.assertIsNone(
            e.contrasts(dict.fromkeys(d.REGIMES, m))[
                "stable-random.conditional." + e.MAIN
            ]
        )

    def test_population_and_actuation_records_cannot_be_interchanged(self):
        policy = d.SEEDS[0]
        with (
            TemporaryDirectory() as folder,
            patch.object(d.n.r, "read", return_value=model()),
        ):
            root = Path(folder)
            (root / f"history-{policy - 38000}.json.gz").write_bytes(b"eye")
            (root / f"buffered-{policy}.json.gz").write_bytes(b"controller")
            opts = {
                "root": root,
                "policies": root,
                "seeds": (policy,),
                "design": DESIGN,
            }
            d.study(out=root / "p", **opts)
            opts.update({"out": root / "a", "populations": root / "p", "repeats": 1})
            rows = e.study(**opts)
            self.assertEqual(e.study(**opts, audit=True), rows)
            self.assertEqual(e.study(**opts, reproduce=True), rows)
            opts["batch_size"] = 64
            with self.assertRaises(ValueError):
                e.study(**opts, audit=True)
            opts["out"] = root / "p"
            with self.assertRaises(ValueError):
                e.study(**opts)

    @unittest.skipUnless(torch.cuda.is_available(), "needs CUDA")
    def test_cpu_can_rebuild_gpu_first_contacts(self):
        values = a.sample(model().cuda(), *self.args, repeats=1)
        hit = a.decisions(values, *self.args, repeats=1)
        self.assertTrue(hit.any())
        self.assertFalse(hit.all())
