"""Check the sensor boundary, active motion, steering and the detour study."""

import copy
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from alife.experiments import detours as d
from alife.experiments import evaluate_detours as e
from alife.experiments.archive import load
from alife.habitats import detour as h
from alife.neural import turning as net
from alife.spatial import barriers
from examples.detour import walk
from tools import detour_report as report
from tools.export_detours import export


class SolidTests(unittest.TestCase):
    def test_point_parallel_tangent_and_fast_crossing(self):
        box = torch.tensor([[1.0, 0.0, 0.25, 0.5]])
        x, y, dx, dy = torch.tensor(
            [
                [0.0, 0.0, 3.0, 0.0],
                [1.0, 0.0, 0.0, 0.0],
                [-1.0, 0.0, 0.0, 0.0],
                [0.0, 0.5, 3.0, 0.0],
                [0.0, 0.501, 3.0, 0.0],
                [0.5, 0.0, 0.0, 2.0],
                [1.0, -2.0, 0.0, 3.0],
                [3.0, 1.0, -3.0, -2.0],
                [0.0, -0.6, 0.5, 0.0],
            ]
        ).T
        hit = barriers.intersects(x, y, dx, dy, box)
        self.assertEqual(
            hit.tolist(), [True, True, False, True, False, False, True, True, False]
        )
        self.assertTrue(barriers.intersects(x, y, dx, dy, box, 0.25)[-1])
        self.assertFalse(barriers.intersects(x, y, dx, dy, box[:0]).any())

    def test_independent_intersection(self):
        gen = torch.Generator().manual_seed(1102)
        x, y, dx, dy = torch.randn(4, 300, 7, generator=gen, dtype=torch.float64)
        boxes = torch.rand(300, 1, 6, 4, generator=gen, dtype=torch.float64)
        dx[::5] = 0
        dy[::4] = 0
        for r in (0, h.DEFAULT.radius):
            args = (x, y, dx, dy, boxes, r)
            self.assertTrue(torch.equal(barriers.intersects(*args), e.slab(*args)))

    def test_stop_rather_than_slide(self):
        z = torch.zeros(1)
        box = torch.tensor([[0.16, 0.0, 0.005, 2.0]])
        new, dx, dy = h.stride(z, z + 2)
        self.assertAlmostEqual(new.item(), 0.48)
        a, b, hit, fed = h.land(z, z, dx, dy, box, torch.tensor([[0.36, 0.0]]))
        self.assertEqual([a.item(), b.item(), hit.item(), fed.item()], [0, 0, 1, False])


class ReceptionTests(unittest.TestCase):
    def test_additive_concentration_and_local_contact(self):
        z = torch.zeros(1)
        air = torch.tensor([[0.0, 1.0, 1.0], [0.0, 0.0, 0.25]])
        box = torch.tensor([[0.3, -0.2, 0.03, 0.03]])

        def read(mode):
            return h.survey(z, z, z, z + 1, box, air, mode=mode)[0]

        r = read("intact")
        self.assertEqual(len(r), 6)
        self.assertEqual(r[0], 0.75)
        self.assertGreater(r[2], r[1])
        self.assertEqual(r[3:].tolist(), [1, 0, 1])
        torch.testing.assert_close(read("swap_smell"), r[[0, 2, 1, 3, 4, 5]])
        torch.testing.assert_close(read("swap_whiskers"), r[[0, 1, 2, 4, 3, 5]])
        for change, cols in [
            ("no_touch", [3, 4, 5]),
            ("no_whiskers", [3, 4]),
            ("no_bump", [5]),
            ("no_smell", [0, 1, 2]),
        ]:
            masked = r.clone()
            masked[cols] = 0
            torch.testing.assert_close(read(change), masked)

    def test_edible_targets_and_remote_wood_cannot_change_first_action(self):
        scene = e.field("pocket")
        other = e.field("neither")
        other["meals"] = other["meals"] + 3
        w = torch.tensor(
            load(d.path(d.ROOT, 350102, "mixed"))["weights"], dtype=torch.float64
        )
        a, b = [h.build(s, w, 120).double() for s in (scene, other)]
        first, second = [m(m.start(512)).records["walker"] for m in (a, b)]
        self.assertEqual(set(first.observations), {"readings"})
        self.assertTrue(
            torch.equal(first.observations["readings"], second.observations["readings"])
        )
        self.assertTrue(torch.equal(first.actions["turn"], second.actions["turn"]))

    def test_only_far_end_moves(self):
        p = e.field("pocket")
        for name, i in (("lower", 1), ("upper", 2)):
            q = e.field(name)
            for k in ("start", "meals", "air"):
                self.assertTrue(torch.equal(p[k], q[k]))
            self.assertTrue(
                torch.equal(p["wood"][:, [0, 3 - i]], q["wood"][:, [0, 3 - i]])
            )
            a, b = p["wood"][:, i], q["wood"][:, i]
            self.assertTrue(torch.equal(a[:, 0] + a[:, 2], b[:, 0] + b[:, 2]))
            self.assertTrue(torch.equal(a[:, 0] - a[:, 2] - 7, b[:, 0] - b[:, 2]))

    def test_recurrence_can_be_cut_independently(self):
        x = torch.zeros(2, 6)
        y = torch.ones(2, 4)
        w = torch.zeros(net.parameters())
        self.assertEqual(len(w), 49)
        w[6] = w[44] = 1.0
        self.assertTrue((net.motor(x, y, w)[0] > 0).all())
        self.assertFalse(net.motor(x, y, w, recurrent=False)[0].any())
        self.assertFalse(net.motor(x, torch.zeros_like(y), w)[0].any())

    def test_one_meal_including_last_step(self):
        world = d.sample(2, 4, "open")
        world["start"].zero_()
        world["meals"][:, 0] = torch.tensor([[0.3, 0.0], [0.45, 0.0]])
        w = torch.zeros(49)
        model = h.build(world, w, 2)
        first = model(model.start(2))
        second = model(first.state)
        for move, expected in [(first, [True, False]), (second, [False, True])]:
            rec = move.records["walker"]
            self.assertEqual(rec.events["ate"].flatten().tolist(), expected)
            self.assertFalse(rec.died.any())
        self.assertEqual(
            second.state.groups["walker"].body["energy"].flatten().tolist(), [1, 0]
        )
        world["meals"] += 3
        run = h.build(world, w, 1)
        self.assertTrue(run(run.start(2)).records["walker"].died.all())


class DetourTests(unittest.TestCase):
    def test_training_score_only_for_a_meal(self):
        torch.testing.assert_close(
            d.score(torch.tensor([0.0, 1.0, 120.0]), 120),
            torch.tensor([0.0, 1.0, 1 - 0.5 * 119 / 120]),
        )
        cfg = d.Search(count=16, cases=4, steps=26, rounds=4, elite=4)
        a, b = [d.training(cfg, 1091, 3, mixture) for mixture in d.MIX.values()]
        for k in a:
            self.assertEqual(torch.equal(a[k], b[k]), k != "wood")
        with TemporaryDirectory() as root:

            def fit(mode):
                return d.fit(Path(root), 1091, "mixed", mode=mode, cfg=cfg)

            result = fit("run")
            self.assertEqual(result, fit("repeat"))
            self.assertEqual(result, fit("audit"))
            changed = copy.deepcopy(result)
            changed["weights"][0] += 1
            with self.assertRaisesRegex(ValueError, "weights"):
                d.optimize(1091, "mixed", cfg=cfg, stored=changed)
            changed["search"]["steps"] -= 1
            with self.assertRaisesRegex(ValueError, "Archive"):
                d.optimize(1091, "mixed", cfg=cfg, stored=changed)

    def test_examples_and_transfer_to_batched_simulation(self):
        for seed, answer, turn in (
            (350102, [79, 0, 79], -27),
            (350101, [72, 72, 0], 27),
        ):
            weights = torch.tensor(
                load(d.path(d.ROOT, seed, "mixed"))["weights"], dtype=torch.float64
            )
            for k, arrived in zip(("pocket", "lower", "upper"), answer, strict=True):
                t, (i, a, b) = walk(seed, k)
                self.assertEqual(t, arrived)
                self.assertEqual((i, round(a)), (9, turn))
                self.assertLess(a * b, 0)
                sample = {key: x[18:19] for key, x in e.field(k).items()}
                self.assertEqual(d.outcomes(sample, weights[None], 120).item(), t)

    def test_measured_cases_and_browser_export(self):
        data = load(d.ROOT / "trials.json.gz")
        self.assertEqual(report.summarize(data)[0], load(d.ROOT / "summary.json"))
        self.assertEqual(export(), json.loads(Path("docs/detours.json").read_text()))
        one = data["trials"]["mixed-351001"]["upper"]
        wrong = {**one, "blocked": one["blocked"][:40]}
        with self.assertRaises(ValueError):
            report.metrics("upper", wrong)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA not present")
    def test_captured_trajectories(self):
        cfg = d.Search(count=16, cases=3, steps=42, rounds=2, elite=4)
        run = d.Trials(cfg, "cuda")
        for i in range(2):
            worlds = d.training(cfg, 42, i, d.MIX["mixed"])
            weights = torch.zeros(16, net.parameters())
            weights[0, 48] = 2
            torch.testing.assert_close(
                run(worlds, weights), d.outcomes(worlds, weights, cfg.steps)
            )
