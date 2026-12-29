from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless
from unittest.mock import patch

import torch

from alife.analysis import visitors as a
from alife.analysis.measurements import decode, encode
from alife.experiments import visitors as e
from alife.habitats import visitors as v
from tests.test_risk import model
from tools import inspect_visitors as alone


class Visits(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.case = v.draw(259280, 32)
        cls.brain = model()
        cls.commands = a.measure(cls.brain, cls.case)

    def test_paired_orthogonal_colors_and_host_boundary(self):
        case = self.case
        frame = case.palette
        torch.testing.assert_close(
            frame @ frame.transpose(-1, -2), torch.eye(4).expand(32, 4, 4)
        )
        for mode, cos in (
            ("same", 1.0),
            ("switched", 0.0),
            ("novel", 0.0),
            ("close", 0.95),
            ("changed", 0.8),
        ):
            old, now = v.coatings(case, mode)
            torch.testing.assert_close((old * now).sum(-1), torch.full((32, 2), cos))
        first = v.guests(case, old, encounter=0)
        other = v.guests(case, old, encounter=0, rename=True)
        second = v.guests(case, old, encounter=1)
        self.assertTrue(torch.equal(first.active, ~second.active))
        self.assertTrue(torch.equal(first.ids, other.ids.flip(1)))
        center = torch.zeros_like(case.axis)
        obs = first.observe(center)
        self.assertEqual(obs.shape, (32, 1, 64, 6))
        self.assertTrue(torch.equal(obs, other.observe(center)))
        self.assertTrue(torch.equal(first.contact(center, center), first.active))
        self.assertEqual(
            set(a.observations(obs, torch.ones(32, 1, 2))),
            {"spectrum", "internal", "last_touch", "feedback"},
        )

    @torch.inference_mode()
    def test_meals_injury_and_counterfactual_exchange(self):
        case = self.case
        x = a.prepare(self.brain, case, 0)
        y = a.prepare(self.brain, case, 1)
        self.assertFalse(x["panoramas"].any())
        self.assertTrue(torch.equal(x["keys"], y["keys"]))
        self.assertTrue(torch.equal(a.exchange(x)["effects"], y["effects"]))
        self.assertFalse(torch.equal(x["effects"], y["effects"]))
        for k in x:
            if k != "effects":
                self.assertTrue(torch.equal(x[k], a.exchange(x)[k]))
        self.assertTrue(
            torch.equal(x["effects"][..., 0, 1].flatten().long(), 1 - case.first)
        )
        mixed = a.prepare(self.brain, case, 0, mixed=True)
        self.assertTrue(mixed["effects"][..., :2, 0].eq(1).all())
        shared = a.prepare(self.brain, case, 0, shared=True)
        self.assertTrue(shared["occupied"].sum(-1).eq(1).all())
        with self.assertRaises(ValueError):
            a.exchange(shared)

    def test_symmetric_contacts_and_tracking(self):
        center = torch.zeros_like(self.case.axis)
        pair = v.guests(
            self.case,
            self.case.palette[:, :2],
            position=0.31 * v.pair_axes(self.case),
            subject=center,
        )
        self.assertTrue(pair.contact(center, center).all())
        self.assertFalse(pair.contact(center, 0.065 * self.case.axis)[:, 1].any())
        cross = self.case.axis.flip(-1) * torch.tensor([1.0, -1.0])
        move = v.guests(
            self.case,
            self.case.palette[:, :2],
            position=pair.position,
            subject=0.2 * cross,
            path="pursuit",
        )
        self.assertTrue(((move.velocity * cross).sum(-1) > 0).all())
        self.assertTrue(
            torch.allclose(
                move.velocity.norm(dim=-1),
                torch.full((32, 2), v.SPEED, dtype=torch.double),
            )
        )

    def test_role_scores_ties_misses_and_switches(self):
        who = torch.tensor([[1, 2, 3, 0, 2, 1], [2, 1, 3, 0, 2, 3]])
        x = a.outcomes(who)
        self.assertEqual(x["score"].tolist(), [1, -1, 0, 0, 0, 0.5])
        self.assertEqual(x["switch"].tolist(), [1, 1, 0, 0, 0, 0])
        torch.testing.assert_close(
            sum(x[k] for k in ("meal", "injury", "tie", "miss")),
            torch.ones(6, dtype=torch.double),
        )
        torch.testing.assert_close(
            x["score"].mean(), x["meal"].mean() - x["injury"].mean()
        )
        self.assertEqual(x["changed"].sum(), 3)

    def test_independent_geometry_audit(self):
        shape = torch.Size((2, 2, len(a.ARMS), 2, 8, self.case.count))
        choices = a.recover(self.commands, self.case)
        self.assertEqual(choices.shape, (2, 2, len(a.ARMS), 2, 32))
        for invalid in (0, 10, 11, 39, 40):
            data = decode(self.commands, shape)
            data[0, 0, 1, 0, 0, 0] = invalid
            with self.assertRaises(ValueError):
                a.recover(encode(data), self.case)
        data = decode(self.commands, shape)
        data[0, 0, -1, 1, 0, 0] = data[0, 0, -1, 1, 0, 0] % 9 + 1
        with self.assertRaisesRegex(ValueError, "identities"):
            a.recover(encode(data), self.case)

    def test_projection_precedes_contact_and_excludes_absent_visitor(self):
        case = replace(
            self.case,
            axis=torch.tensor([[[1.0, 0.0]]], dtype=torch.double).expand_as(
                self.case.axis
            ),
        )
        code = torch.full((1, v.STEPS, case.count), 2)
        code[:, 3] += 10
        code[:, 4:] = 0
        u = alone.projected(code, case)
        torch.testing.assert_close(u, torch.ones_like(u))
        hit = a.contacts_at_first_hit(code, case, ("straight",), only=0)
        self.assertTrue((hit == 1).all())
        with self.assertRaises(ValueError):
            a.contacts_at_first_hit(code, case, ("straight",), only=1)
        code.fill_(6)
        u = alone.projected(code, case)
        torch.testing.assert_close(u, -torch.ones_like(u))
        code[:, 1] = 12
        with self.assertRaises(ValueError):
            alone.projected(code, case)

    def test_visitors_alone_share_the_original_histories(self):
        runs = alone.solos(self.brain, self.case)
        row = alone.inspect(self.commands, runs, self.case)
        self.assertEqual(len(row), len(a.NEED) * len(alone.ARMS) * 5)
        self.assertTrue(all(-1 <= v <= 1 for v in row.values()))
        with self.assertRaises(ValueError):
            alone.inspect(self.commands, runs[:1], self.case)
        with self.assertRaises(ValueError):
            alone.inspect(self.commands, runs[::-1], self.case)

    def test_archive_binding_and_exact_replay(self):
        p = e.SEEDS[0]
        with (
            TemporaryDirectory() as temp,
            patch.object(e.r, "read", return_value=model()),
        ):
            path = Path(temp)
            (path / f"buffered-{p}.json.gz").write_bytes(b"motor")
            eye = path / f"history-{p - 38000}.json.gz"
            eye.write_bytes(b"eye")
            opts = {
                "root": path,
                "policies": path,
                "out": path,
                "count": 4,
                "seeds": [p],
            }
            expected = e.study(**opts)
            self.assertEqual(expected, e.study(**opts, audit=True))
            self.assertEqual(expected, e.study(**opts, reproduce=True))
            eye.write_bytes(b"new")
            with self.assertRaises(ValueError):
                e.study(**opts, audit=True)

    @skipUnless(torch.cuda.is_available(), "needs CUDA")
    def test_cpu_recovers_captured_contacts_from_cuda(self):
        c = v.draw(259262, 128)
        raw = a.measure(model().cuda(), c.to("cuda"))
        self.assertIn(a.MAIN, a.describe(raw, c))
