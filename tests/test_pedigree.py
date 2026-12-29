import unittest

import torch

from alife.analysis.pedigree import Pedigree, events
from alife.core import Genome, Trait
from alife.habitats import nursery as h
from tests.test_risk import model


class FamilyHistory(unittest.TestCase):
    def setUp(self):
        self.start = torch.tensor([[True, True, False], [False, False, True]])
        self.codes = torch.zeros(6, 2, 3, dtype=torch.long)
        # The first founder has a child in the second founder's slot as the
        # latter dies of cause 3. Every later child takes a different slot.
        self.codes[0, 0, 1] = 13
        self.codes[0, 1, 0] = 3
        self.codes[1, 0, 2] = 2
        self.codes[1, 1, 0] = 4
        self.codes[2, 0, 0] = 7
        self.codes[3, 0, 1] = 9
        self.codes[4, 0, 2] = 6
        self.codes[5, 0, 0] = 7
        self.tree = Pedigree.reconstruct(self.start, self.codes)

    def test_parent_and_slot_occupant_are_separate(self):
        tree = self.tree
        chain = tree.ancestry(0, 7)
        self.assertEqual(tree.generation[chain].tolist(), list(range(7)))
        self.assertEqual(tree.uid[chain].tolist(), [0, 2, 3, 4, 5, 6, 7])
        self.assertEqual(tree.slot[chain].tolist(), [0, 1, 2, 0, 1, 2, 0])
        self.assertTrue(tree.founder[chain].eq(0).all())
        self.assertEqual(tree.ancestry(1, 1), [2, 4])
        self.assertEqual(tree.cause[:5].tolist(), [1, 3, 0, 2, 1])
        self.assertEqual(tree.living(0).tolist(), [[0, 1, -1], [-1, -1, 2]])
        self.assertEqual(tree.living(1).tolist(), [[0, 3, -1], [4, -1, 2]])
        self.assertEqual(tree.living(6).tolist(), [[9, 7, 8], [-1, -1, 2]])
        with self.assertRaises(ValueError):
            tree.ancestry(1, 4)
        with self.assertRaises(ValueError):
            tree.living(7)

    def test_preserves_signed_replacements_including_a_return_to_zero(self):
        tree = self.tree
        x = torch.zeros(10, 19)
        x[:, 1] = -0.3
        x[3, 0] = 1
        x[3:, 18] = 0.15
        book = tree.changes(x)
        torch.testing.assert_close(tree.inherit(book, 19), x, rtol=0, atol=0)
        for k in book:
            with self.assertRaises(ValueError):
                tree.inherit({**book, k: "AA=="}, 19)

    def test_empty_families_and_no_mutations(self):
        for founders in (self.start, torch.zeros_like(self.start)):
            tree = Pedigree.reconstruct(founders, torch.zeros_like(self.codes))
            links = torch.ones(len(tree.birth), 9)
            self.assertTrue(torch.equal(links, tree.inherit(tree.changes(links), 9)))
        zero = torch.zeros(10, 16)
        self.assertTrue(
            torch.equal(zero, self.tree.inherit(self.tree.changes(zero), 16))
        )

    def test_invalid_parent_death_reuse_and_duplicate_offspring(self):
        for slot, value in ((0, 4), (0, 2), (1, 3), (1, 6), (2, 7)):
            data = self.codes.clone()
            data[0, 1, slot] = value
            with self.assertRaises(ValueError, msg=(slot, value)):
                Pedigree.reconstruct(self.start, data)

    @torch.inference_mode()
    def test_rebuild_births_and_mutations_from_live_simulation(self):
        sim = h.build(
            model(),
            Genome(w=Trait(0, spread=0.12, mutation=0.3, probability=0.1, shape=(10,))),
            cfg=h.replace(h.SCENE, surfaces=72),
            founders=3,
            capacity=6,
        )
        state = sim.start(4, seed=257921)
        start = state.groups[h.GROUP]
        history = [start]
        labels = [start.genes["w"][start.alive]]
        codes = []
        for _ in range(64):
            before = state.groups[h.GROUP]
            step = sim(state)
            state = step.state
            pop, row = state.groups[h.GROUP], step.records[h.GROUP]
            history.append(pop)
            codes.append(events(before, pop, row))
            labels.append(pop.genes["w"][row.newborn])
        tree = Pedigree.reconstruct(start.alive, torch.stack(codes))
        self.assertGreater(len(tree.uid), int(start.alive.sum()))
        x = tree.inherit(tree.changes(torch.cat(labels)), 10)
        for tick, pop in enumerate(history):
            occupied = tree.living(tick)
            self.assertTrue(torch.equal(occupied.ge(0), pop.alive))
            idx = occupied[pop.alive]
            self.assertTrue(torch.equal(tree.uid[idx], pop.uid[pop.alive]))
            self.assertTrue(
                torch.equal(tree.generation[idx], pop.generation[pop.alive])
            )
            self.assertTrue(torch.equal(x[idx], pop.genes["w"][pop.alive]))
            self.assertTrue(torch.equal(tick - tree.birth[idx], pop.age[pop.alive]))
