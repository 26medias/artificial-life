import unittest
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from alife.analysis import routes as a
from alife.core import Layout
from alife.experiments import routes as exp
from alife.habitats import routes as h
from alife.learning import routes as learning
from alife.neural.routes import MapSpec, RouteController, TransitionMemory

SEED = 207000
SMALL = a.Design(7, 18, 4)
TRAIN = replace(learning.FIT, batches=4, batch=16, check=32)


class Memory(unittest.TestCase):
    def setUp(self):
        self.layout = Layout(1, 1, torch.device("cpu"))

    def visit(self, book, state, key, action, outcome=(0.0, 0.0)):
        code = torch.eye(book.spec.width)[key].view(1, 1, -1)
        seen = book.observe(state, code, torch.tensor([[outcome]]))
        return {**seen, "command": torch.tensor([[action]])}

    def test_one_sequence_can_support_two_goals_without_a_new_visit(self):
        book = TransitionMemory(2, MapSpec(width=5, capacity=6))
        state = book.initial(self.layout)
        for key, action, food in (
            (0, 0, (0.0, 0.0)),
            (1, 0, (0.0, 0.0)),
            (2, 0, (1.0, 0.0)),
            (0, 1, (0.0, 0.0)),
            (3, 1, (0.0, 0.0)),
            (4, 1, (0.0, 1.0)),
            (0, 0, (0.0, 0.0)),
        ):
            state = self.visit(book, state, key, action, food)
        left = torch.tensor([[[1.0, 0.0]]])
        right = left.flip(-1)
        for value in (left, right):
            immediate, planned = book.scores(state, value)
            self.assertFalse(immediate.any())
            self.assertFalse(book.scores(state, value, depth=1)[1].any())
            # The other arm loops back to the junction in three moves.
            # The chosen nutrient is two moves away via the short path,
            # or five via that loop.
            torch.testing.assert_close(
                book.scores(state, value, depth=4)[1], 0.8 * value
            )
            torch.testing.assert_close(planned, 0.8 * value + 0.8**4 * (1 - value))
            self.assertTrue(book.scores(state, value, rewired=True)[0].equal(immediate))
        self.assertEqual(state["count"].item(), 5)
        self.assertTrue(book.scores(state, torch.zeros_like(left))[1].eq(0).all())

    def test_replacement_invalidates_every_reference(self):
        book = TransitionMemory(1, MapSpec(width=4, capacity=2))
        state = book.initial(self.layout)
        for k in (0, 1, 0):
            state = self.visit(book, state, k, 0, (1.0, 1.0))
        self.assertTrue(state["destinations"].ge(0).all())
        self.assertTrue(state["consequences"].eq(1).all())
        # Replace the previous source itself. It cannot write an edge
        # from its replacement to that same replacement.
        fresh = self.visit(book, state, 2, 0, (1.0, 0.0))
        self.assertFalse(fresh["destinations"].ge(0).any())
        self.assertFalse(fresh["consequences"].any())
        self.assertTrue(state["destinations"].ge(0).all())
        later = self.visit(book, fresh, 3, 0, (0.0, 1.0))
        self.assertEqual(later["destinations"].tolist(), [[[[1], [-1]]]])
        self.assertEqual(later["consequences"][0, 0, 0, 0].tolist(), [0, 1])

    def test_records_belong_to_individuals_and_the_first_action_has_no_history(self):
        layout = Layout(2, 3, torch.device("cpu"))
        book = TransitionMemory(3, MapSpec(width=2, capacity=3))
        initial = book.initial(layout)
        z = torch.tensor([1.0, 0.0]).expand(2, 3, 2)
        x = book.observe(initial, z, layout.full(1.0, 2))
        self.assertFalse(x["consequences"].any())
        x["command"] = torch.arange(3).expand(2, -1)
        private = layout.zeros(2)
        private[0, 2] = 1
        after = book.observe(x, z.flip(-1), private)
        self.assertEqual(after["consequences"].sum(), 2)
        self.assertTrue(after["consequences"][0, 2, 0, 2].eq(1).all())
        with self.assertRaises(ValueError):
            book.observe(x, z[..., 0], private)
        with self.assertRaises(ValueError):
            book.scores(x, z, depth=0)
        with self.assertRaises(ValueError):
            TransitionMemory(0)
        with self.assertRaises(ValueError):
            MapSpec(match=1.1)


class Routes(unittest.TestCase):
    def setUp(self):
        self.mix, self.encoder, _ = learning.train(SEED, TRAIN)

    def test_sensory_fit_and_restore_are_reproducible(self):
        data = exp.fit_encoder(SEED, TRAIN)
        matrix, model = exp.restore(data, TRAIN)
        self.assertTrue(matrix.equal(self.mix))
        self.assertTrue(model.encode(matrix.T).equal(self.encoder.encode(matrix.T)))
        self.assertEqual(len(data["report"]["losses"]), TRAIN.batches)
        data["mixing"][0][0] += 12
        with self.assertRaises(ValueError):
            exp.restore(data, TRAIN)

    @torch.inference_mode()
    def test_no_site_goal_or_graph_in_receptors(self):
        for space in h.SPACES.values():
            sim = h.build(
                space,
                self.mix,
                RouteController(self.encoder, space.actions),
                slots=3,
                debug=True,
            )
            state = sim.start(3, seed=SEED)
            step = sim(state)
            one = step.records[h.GROUP]
            self.assertEqual(set(one.observations), {"texture", "internal", "intake"})
            fields = {**state.fields, "supply": state.fields["supply"].flip(2)}
            two = sim(replace(state, fields=fields)).records[h.GROUP]
            self.assertTrue(one.actions["motor"].equal(two.actions["motor"]))
            self.assertTrue(
                one.observations["texture"].equal(two.observations["texture"])
            )
            self.assertFalse(one.signals["scores"].any())
            testing = a.need(step.state, 0)
            self.assertTrue(step.state.groups[h.GROUP].body["stores"].eq(1).all())
            self.assertTrue(testing.groups[h.GROUP].body["stores"][..., 0].eq(0).all())

    def test_geometry_and_choice_checks_run_in_every_world(self):
        for space in h.SPACES.values():
            data = a.sample(
                self.encoder, self.mix, space, "distinct", SEED, design=SMALL
            )
            twin = a.sample(
                self.encoder, self.mix, space, "repeated", SEED, design=SMALL
            )
            exp.matched(data, twin, space, SMALL)
            report = a.inspect(data, space, SMALL)
            self.assertEqual(report["plan.success"].shape, (SMALL.steps,))
            self.assertEqual(report["random.changed"].item(), 0)
            self.assertTrue((report["plan.success"].diff() >= 0).all())
            shape = torch.Size(
                (SMALL.steps, SMALL.worlds, len(a.COLUMNS) + space.actions)
            )
            for k in (0, 1, 2, 4, 6, 7, 8):
                corrupt = deepcopy(data)
                events = a.decode(corrupt["plan"][0], shape)
                events[0, 0, k] = 250
                corrupt["plan"][0] = a.encode(events)
                with self.assertRaises(ValueError):
                    a.inspect(corrupt, space, SMALL)
            bad = deepcopy(data)
            bad["wiring"] = a.encode(torch.zeros(SMALL.worlds, space.actions))
            with self.assertRaises(ValueError):
                a.inspect(bad, space, SMALL)

    def test_observer_resolves_shortest_paths_and_no_eligible_moves(self):
        graph = torch.tensor([[[1, 1], [1, 2], [0, 1]], [[1, 2], [2, 0], [0, 0]]])
        d = a.distances(graph, torch.tensor([2, 2]))
        self.assertEqual(d.tolist(), [[2, 1, 0], [1, 1, 0]])
        tiny = h.Space((2,))
        data = a.sample(self.encoder, self.mix, tiny, "distinct", SEED, design=SMALL)
        row = a.inspect(data, tiny, SMALL)
        self.assertEqual(row["eligible"].item(), 0)
        self.assertIsNone(row["plan.shortest"])
        self.assertIsNone(row["plan-immediate.shortest"])
        with self.assertRaises(ValueError):
            a.distances(torch.arange(3).reshape(1, 3, 1), torch.tensor([2]))

    def test_replay_including_network_and_small_capacity(self):
        spec = replace(a.SPEC, capacity=3)
        with TemporaryDirectory() as folder:
            root = Path(folder)
            opts = {"design": SMALL, "fit": TRAIN, "spec": spec, "out": root}
            seed = exp.SEEDS[-1]
            first = exp.trial(seed, **opts)
            self.assertIn(exp.PRIMARY, first)
            for op in ("resume", "audit", "reproduce"):
                repeated = exp.trial(seed, **opts, **{op: True})
                self.assertTrue(first[exp.PRIMARY].equal(repeated[exp.PRIMARY]))
            with self.assertRaises(ValueError):
                exp.trial(seed, root, design=SMALL, audit=True)

    @unittest.skipUnless(
        torch.cuda.is_available(), "Place memory and carry-over on GPU"
    )
    def test_observer_can_recover_every_gpu_route(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            opts = {"fit": TRAIN, "design": SMALL, "out": root, "seed": exp.SEEDS[-1]}
            first = exp.trial(**opts, device="cuda")
            second = exp.trial(**opts, device="cuda", reproduce=True)
            local = exp.trial(**opts, audit=True)
            for row in (second, local):
                self.assertTrue(first[exp.PRIMARY].equal(row[exp.PRIMARY]))
