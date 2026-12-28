import unittest

import torch

from alife.core import BrainBatch, Controller, Decision, Genome, Trait, gather, select
from alife.experiments import hunger
from alife.habitats.roaming import build
from alife.neural.motor_history import Practice
from alife.spatial import Box, Grid, circle, sphere
from examples.hosted import run


class Sum(Controller):
    """Use a measurable private history and a separate random decision."""

    def initial(self, layout, genes):
        return {"x": layout.zeros(), "prior": genes["origin"]}

    def forward(self, observations, memory, genes, rng):
        assert set(observations) == {"amplitude"}
        assert set(memory) == {"x", "prior"}
        assert set(genes) == {"origin"}
        value = memory["x"] + observations["amplitude"]
        return Decision(
            {"drive": value, "draw": rng.uniform(*value.shape)},
            {"x": value, "prior": memory["prior"]},
            {"birth": memory["prior"], "heard": observations["amplitude"]},
        )


def sensors(rows):
    return {"amplitude": torch.tensor(rows, dtype=torch.float32)}


class HostTest(unittest.TestCase):
    def setUp(self):
        self.genome = Genome(origin=Trait(0.1, spread=1.2, shape=(2, 3)))
        self.pool = BrainBatch(Sum(), 4, genome=self.genome, debug=True)

    def test_hosted_example_recycles_a_slot_without_reusing_a_forecast(self):
        frames = run()
        self.assertEqual(frames, run(reorder=False))
        self.assertEqual(frames[8][77]["slot"], frames[7][21]["slot"])
        self.assertEqual(frames[8][77]["prediction_error"], [0.0, 0.0])
        self.assertNotEqual(frames[8][52]["prediction_error"], [0.0, 0.0])
        self.assertEqual(frames[8][77]["levels"], frames[0][21]["levels"])

    def test_sort_drop_add_pad_and_reuse(self):
        first = self.pool(
            self.pool.start(seed=81),
            torch.tensor([[40, 3, 12]]),
            sensors([[2, 4, 8]]),
        )
        self.assertEqual(first.slots.tolist(), [[2, 0, 1]])
        saved = first.state.memory["x"].clone()
        step = self.pool(
            first.state,
            torch.tensor([[12, 4, -1, 40]]),
            sensors([[0.5, 1, float("nan"), 0.25]]),
        )
        self.assertEqual(step.slots.tolist(), [[1, 0, -1, 2]])
        self.assertEqual(step.actions["drive"].tolist(), [[8.5, 1, 0, 2.25]])
        self.assertFalse(step.signals["birth"][0, 2].any())
        self.assertFalse(step.state.memory["x"][0, 3])
        self.assertEqual(step.state.uid.tolist(), [[4, 12, 40, -1]])
        self.assertTrue(
            torch.equal(
                first.state.genes["origin"][:, 1:3], step.state.genes["origin"][:, 1:3]
            )
        )
        self.assertFalse(
            torch.equal(
                first.state.genes["origin"][:, 0], step.state.genes["origin"][:, 0]
            )
        )
        self.assertTrue(torch.equal(saved, first.state.memory["x"]))
        vacant = self.pool(step.state, torch.tensor([[-1]]), sensors([[1000]]))
        self.assertFalse(vacant.state.genes["origin"].any())
        self.assertFalse(vacant.state.memory["x"].any())
        self.assertEqual(vacant.slots.item(), -1)
        returned = self.pool(vacant.state, torch.tensor([[40]]), sensors([[10]]))
        self.assertEqual(returned.actions["drive"].item(), 10)

    def test_end_of_life_parent_gives_genes_and_no_private_history(self):
        old = self.pool(
            self.pool.start(2, seed=123),
            torch.tensor([[5, 90], [5, 1]]),
            sensors([[80, 70], [9, 17]]),
        )
        step = self.pool(
            old.state,
            torch.tensor([[12, 90, 13], [1, 12, 13]]),
            sensors([[3, 4, 5], [6, 7, 8]]),
            parent=torch.tensor([[5, -1, 5], [-1, 5, 5]]),
        )
        self.assertEqual(step.actions["drive"].tolist(), [[3, 74, 5], [23, 7, 8]])
        inherited = step.signals["birth"]
        self.assertTrue(torch.equal(inherited[:, 2], old.signals["birth"][:, 0]))
        self.assertTrue(torch.equal(inherited[0, 0], inherited[0, 2]))
        self.assertTrue(torch.equal(inherited[1, 1], inherited[1, 2]))
        self.assertFalse(torch.equal(inherited[0, 2], inherited[1, 2]))

    def test_permuting_rows_changes_neither_mutation_nor_choices(self):
        pool = BrainBatch(
            Sum(), 6, genome=Genome(origin=Trait(0.0, 1.0, 0.3, shape=(2, 3)))
        )
        a = b = pool.start(3, seed=1712)
        ids = torch.tensor([[300, 2, 6, 4], [1, -1, 0, 26], [17, 18, -1, -1]])
        rng = torch.Generator().manual_seed(337)
        for t in range(25):
            parent = torch.full_like(ids, -1)
            if t:
                parent[:, 0] = ids[:, 0]
                ids[:, 0] += 1000
            order = torch.rand(3, 4, generator=rng).argsort(1)
            x = torch.rand(3, 4, generator=rng)
            left = pool(a, ids, {"amplitude": x}, parent=parent)
            right = pool(
                b,
                gather(ids, order),
                {"amplitude": gather(x, order)},
                parent=gather(parent, order),
            )
            self.assertTrue(torch.equal(gather(left.slots, order), right.slots))
            for k, v in left.actions.items():
                self.assertTrue(torch.equal(gather(v, order), right.actions[k]))
            if t:
                self.assertFalse(
                    torch.equal(left.state.genes["origin"], a.genes["origin"])
                )
            a, b = left.state, right.state
            self.assertTrue(torch.equal(a.uid, b.uid))
            self.assertTrue(torch.equal(a.genes["origin"], b.genes["origin"]))
            self.assertTrue(torch.equal(a.memory["x"], b.memory["x"]))

    def test_reject_ambiguous_identity_and_invalid_rows(self):
        with self.assertRaises(ValueError):
            BrainBatch(Sum(), 0)
        first = self.pool(self.pool.start(), torch.tensor([[4]]), sensors([[1]])).state
        for uid, parent in [
            ([4, 4], [-1, -1]),
            ([-2], [-1]),
            ([6], [3]),
            ([4], [4]),
            ([-1], [4]),
            ([9], [-2]),
            ([4.0], [-1]),
            ([4], [3, -1]),
            ([1, 2, 3, 4, 5], [-1] * 5),
        ]:
            with self.subTest(uid=uid, parent=parent), self.assertRaises(ValueError):
                self.pool(
                    first,
                    torch.tensor([uid]),
                    sensors([[0] * len(uid)]),
                    parent=torch.tensor([parent]),
                )
        with self.assertRaises(FloatingPointError):
            self.pool(first, torch.tensor([[4]]), sensors([[float("nan")]]))
        with self.assertRaises(ValueError):
            self.pool(first, torch.tensor([[4]]), sensors([[0, 1]]))

    def test_unchanged_population_matches_an_engine_with_a_private_learner(self):
        self.compare("cpu")

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA")
    def test_external_cuda(self):
        self.compare("cuda")

    @torch.inference_mode()
    def compare(self, device):
        for dim, tips in ((2, 4), (3, 7)):
            grid = Grid(Box((8.0,) * dim, True), (8,) * dim)
            sites = (circle if dim == 2 else sphere)(tips) * 1.2
            brain = Practice(hunger.create("immediate", 13), (12.0, 12.0))
            engine = build(brain, grid=grid, offsets=sites, slots=8).to(device)
            outside = BrainBatch(brain, 8, debug=True).to(device)
            world = engine.start(4, seed=901)
            state = outside.start(4, seed=901)
            for t in range(18):
                prior = world.groups["bodies"]
                step = engine(world)
                row = step.records["bodies"]
                ids = prior.uid.roll(t, 1)
                readings = {k: v.roll(t, 1) for k, v in row.observations.items()}
                reply = outside(state, ids, readings)
                state, world = reply.state, step.state
                self.assertTrue(torch.equal(state.uid, prior.uid))
                for name in ("actions", "signals"):
                    values = getattr(reply, name)
                    for k, v in getattr(row, name).items():
                        self.assertTrue(
                            torch.equal(values[k], v.roll(t, 1)), (dim, t, name, k)
                        )
                now = world.groups["bodies"]
                for k, v in now.memory.items():
                    self.assertTrue(
                        torch.equal(select(now.alive, state.memory[k]), v), (dim, t, k)
                    )
