"""Counterfactual supply in a physically repeated landscape."""

import unittest
from dataclasses import replace

import torch

from alife.analysis import tiles as a
from alife.core import RandomStream
from alife.experiments import tiles as e
from alife.habitats import tiles as h
from alife.habitats import wayfinding as w
from alife.learning import routes
from alife.neural.odometry import MotionController

GROUP = h.GROUP
SPACE = w.SPACES["plane"]
DESIGN = a.Design(worlds=4, before=8, block=4)


def models():
    mixture, encoder, _ = routes.train(
        20, replace(routes.FIT, batches=2, batch=12, check=24)
    )
    return mixture, encoder, e.e.create(e.e.SEEDS[0])


class SceneTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        mixture, encoder, network = models()
        actor = MotionController(encoder, network, 4, 2)
        cls.engine = h.build(SPACE, mixture, actor, motion_noise=0.02, debug=True)
        cls.original = w.build(SPACE, mixture, actor, motion_noise=0.02, debug=True)

    def test_unlimited_path_matches_the_original_in_every_receptor(self):
        first = self.engine.start(12, seed=71)
        second = self.original.start(12, seed=71)
        for _ in range(40):
            left, right = self.engine(first), self.original(second)
            for observations in ("observations", "actions", "events"):
                a1, a2 = (
                    getattr(x.records[GROUP], observations) for x in (left, right)
                )
                self.assertEqual(set(a1), set(a2))
                for k in a1:
                    self.assertTrue(a1[k].equal(a2[k]), k)
            first, second = left.state, right.state
        self.assertTrue(first.fields["tile"].any())

    def test_select_copies_without_altering_any_receptor_or_memory(self):
        s = self.engine.start(2, seed=42)
        p = s.groups[GROUP]
        p = replace(
            p, body={**p.body, "position": torch.tensor([[[4.75, 1.0]], [[0.0, 0.0]]])}
        )
        s = replace(
            s,
            groups={GROUP: p},
            fields={
                **s.fields,
                "tile": torch.tensor([[[1, -2]], [[0, 0]]]),
                "sources": torch.tensor(
                    [[[0.25, 1.0], [3.0, 3.0]], [[2.5, 0.0], [0.25, 0.25]]]
                ),
                "visited": torch.tensor([[True, False], [False, False]]),
                "last": torch.tensor([[[0, 0], [22, 9]], [[4, 6], [1, 1]]]),
            },
        )
        nearest = h.restrict(s, "nearest")
        last = h.restrict(s, "last")
        self.assertEqual(
            nearest.fields["keep"].tolist(), [[[2, -2], [1, -2]], [[0, 0], [0, 0]]]
        )
        self.assertEqual(last.fields["keep"][0].tolist(), [[0, 0], [1, -2]])
        for condition in h.BRANCHES:
            branch = h.restrict(s, condition)
            self.assertIs(branch.groups, s.groups)
            first = self.engine(s).records[GROUP]
            paired = self.engine(branch).records[GROUP]
            for k, x in first.observations.items():
                self.assertTrue(x.equal(paired.observations[k]))
            self.assertTrue(
                first.signals["probability"].equal(paired.signals["probability"])
            )
        self.assertFalse(s.fields["limited"].any())
        with self.assertRaises(ValueError):
            h.restrict(s, "reset")

    def test_crossing_a_seam_does_not_move_the_single_retained_source(self):
        # Walk east past x=5 to the copy at 5.5, then farther to 10.5.
        # A wrapping sensor repeats its readings. Only x=5.5 supplies a meal.
        field = self.engine.habitat
        state = self.engine.start(1, seed=17)
        p = state.groups[GROUP]
        p = replace(p, body={**p.body, "position": torch.tensor([[[4.875, 1.0]]])})
        state = replace(
            state,
            groups={GROUP: p},
            fields={
                **state.fields,
                "sources": torch.tensor([[[0.5, 1.0], [3.0, 3.0]]]),
                "disturbed": torch.zeros_like(state.fields["disturbed"]),
            },
        )

        def move(s):
            out = field(
                s,
                {GROUP: {"motion": torch.tensor([[[0.75, 0.0]]])}},
                RandomStream(77, "cpu"),
            )
            pop = replace(s.groups[GROUP], body=out.groups[GROUP].body)
            return replace(s, fields=out.fields, groups={GROUP: pop}), bool(
                pop.body["intake"][0, 0, 0]
            )

        for name in h.BRANCHES:
            s = h.restrict(state, name)
            events = []
            for _ in range(9):
                s, received = move(s)
                events.append(received)
            self.assertEqual(sum(events), 2 if name == "repeated" else 1)
            self.assertTrue(events[0])
            self.assertEqual(s.fields["tile"].flatten().tolist(), [2, 0])
            expected = 2 if name == "repeated" else 1
            self.assertEqual(s.fields["last"][0, 0, 0], expected)


class Reconstruction(unittest.TestCase):
    def test_same_movement_through_first_missed_intake(self):
        x = torch.zeros(4, 1, dtype=torch.long)
        food = torch.zeros(4, 1, 2, dtype=torch.bool)
        food[1, 0, 1] = True
        empty = torch.zeros_like(food)
        y = x.clone()
        y[2] = 1
        row = a.compare(x, food, y, empty)
        self.assertEqual(row["missed"].item(), 1.0)
        self.assertEqual(row["changed"].item(), 0.25)
        with self.assertRaisesRegex(ValueError, "command"):
            a.compare(x, food, y, empty, uniform=True)
        with self.assertRaisesRegex(ValueError, "supply"):
            a.compare(x, empty, x, food)
        y[1] = 1
        with self.assertRaisesRegex(ValueError, "command"):
            a.compare(x, food, y, empty)

    def test_copy_history_has_separate_clocks_and_no_lookahead(self):
        copies = torch.arange(8).view(4, 1, 2, 1)
        meals = torch.tensor([[[1, 0]], [[0, 1]], [[1, 1]], [[0, 0]]])
        last, seen = a.copy_history(copies, meals)
        self.assertEqual(last[:, 0, :, 0].tolist(), [[0, 1], [0, 1], [0, 3], [4, 5]])
        self.assertEqual(seen[:, 0].long().tolist(), [[0, 0], [1, 0], [1, 1], [1, 1]])
        with self.assertRaises(ValueError):
            a.Design(before=7, block=2)

    def test_verify_complete_archive(self):
        mixture, encoder, net = models()
        data = e.generate(
            (encoder, net),
            mixture,
            DESIGN,
            {"bodies": {"plane": 53, "volume": 62}},
            "cpu",
        )
        stats = e.verify(data, DESIGN)
        self.assertIn(e.PRIMARY, stats)
        self.assertEqual(stats["plane.uniform.nearest.changed"].item(), 0)
        self.assertEqual(stats["volume.uniform.last.changed"].item(), 0)
        arm = data["volume"]["records"]["intact"]["nearest"]
        arm["keep"][1][0][0] += 1
        with self.assertRaisesRegex(ValueError, "Retained"):
            e.verify(data, DESIGN)
        arm["keep"][1][0][0] -= 1
        arm["effects"] = "damaged"
        with self.assertRaisesRegex(ValueError, "consequences"):
            e.verify(data, DESIGN)

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_captured_and_ordinary_transfers_agree(self):
        mixture, encoder, net = models()
        opts = {"terrain": SPACE, "seed": 82, "design": DESIGN, "device": "cuda"}
        first = a.sample(encoder, mixture, net, **opts)
        graph = a.sample(encoder, mixture, net, capture=2, **opts)
        self.assertEqual(first, graph)
        a.inspect(graph, SPACE, DESIGN)
