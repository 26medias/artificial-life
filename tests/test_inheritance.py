import unittest
from dataclasses import replace

import torch

from alife.core import Genome, Layout, RandomStream
from alife.experiments.inheritance import (
    ECOLOGY,
    GARDEN,
    TRAIT,
    Redraw,
    Transplant,
    new_world,
    run,
    sample_genes,
)
from alife.neural.sites import SiteBrain, SiteSpec


class InheritanceTests(unittest.TestCase):
    def test_redraw_forgets_parents(self):
        laws = Redraw(drift=TRAIT, marker=TRAIT)
        parents = laws.founders(Layout(4, 8, "cpu"), RandomStream(1, "cpu"))
        other = {k: 1 - v for k, v in parents.items()}
        a = laws.inherit(parents, RandomStream(9, "cpu"))
        b = laws.inherit(other, RandomStream(9, "cpu"))
        torch.testing.assert_close(a, b)
        self.assertFalse(torch.equal(a["drift"], a["marker"]))

    def test_transplant_uses_only_living_genes_and_fresh_state(self):
        brain = SiteBrain(SiteSpec())
        world = new_world(
            brain, ECOLOGY, 0.15, Genome(drift=TRAIT, marker=TRAIT), "cpu"
        )
        state = world.start(7, seed=417)
        first = world(state).state.groups["agents"]
        first.memory["weights"].fill_(0.81)
        first.body["energy"].fill_(0.308)
        first.uid[:, 1::2] = -1
        first.genes["drift"][~first.alive] = 2.0
        chosen = sample_genes(first, torch.rand(7, GARDEN.initial))
        self.assertFalse(chosen["drift"].gt(1).any())
        sim = new_world(brain, GARDEN, 0.55, Transplant(chosen), "cpu")
        new = sim.start(7, seed=826).groups["agents"]
        torch.testing.assert_close(new.genes, chosen)
        torch.testing.assert_close(new.body["drift"], chosen["drift"])
        self.assertFalse(new.memory["weights"].any())
        self.assertTrue(new.body["energy"].eq(10).all())
        self.assertFalse(new.generation.any())

    def test_paired_ledger(self):
        cfg = replace(ECOLOGY, initial=5, capacity=6, steps=16, reversal=8)
        garden = replace(GARDEN, steps=8, reversal=4)
        stats = run(SiteBrain(SiteSpec()), cfg, 5, "cpu", 0.15, garden=garden)
        for births, deaths, remaining in zip(
            stats["births"], stats["deaths"], stats["final_size"], strict=True
        ):
            self.assertEqual(cfg.initial + births - deaths, remaining)
        self.assertEqual(
            len(stats["paired"]["home_difference"]), len(stats["surviving_worlds"])
        )


if __name__ == "__main__":
    unittest.main()
