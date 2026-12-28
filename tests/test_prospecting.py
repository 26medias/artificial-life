import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import torch

from alife.core import Layout, RandomStream, gather
from alife.core.generations import choose_parents
from alife.experiments import prospecting as p
from alife.experiments.archive import load
from alife.habitats.extraction import Yields
from alife.neural.choices import InheritedChoice
from alife.neural.repertoire import RepertoireGenome, separate

SMALL = p.Design(worlds=3, population=8, generations=4, interval=2)
SEED = 180001


class GeneticChoice(unittest.TestCase):
    def test_options_are_interchangeable_and_share_one_set_of_genes(self):
        selector = InheritedChoice()
        layout = Layout(3, 8, torch.device("cpu"))
        rng = RandomStream(SEED, "cpu")
        genes = selector.spec.genome().founders(layout, rng)
        self.assertEqual(selector.spec.loci, 33)
        first = selector.initial(layout, 3)
        index = layout.zeros(dtype=torch.long)
        x, memory, _ = selector(
            {**first, "index": index}, layout.full(9.0), layout.full(0.57), genes
        )
        self.assertTrue((x == 1).all())
        self.assertTrue((memory["actor"].diff(dim=-1) == 0).all())
        perm = torch.tensor((2, 0, 1))
        payoff = rng.uniform(*layout.shape)
        draw = rng.uniform(*layout.shape)
        for _ in range(5):
            rotated = {
                **memory,
                "activity": memory["activity"][:, :, perm],
                "actor": memory["actor"][..., perm],
                "index": perm.argsort()[x],
            }
            _, result, _ = selector(rotated, payoff, draw, genes)
            x, memory, _ = selector({**memory, "index": x}, payoff, draw, genes)
            torch.testing.assert_close(result["actor"], memory["actor"][..., perm])
            torch.testing.assert_close(
                result["activity"], memory["activity"][:, :, perm]
            )
        self.assertTrue(memory["actor"].diff(dim=-1).any())
        self.assertFalse(first["activity"].any())

    def test_rejects_missing_synapses_and_namespace_collisions(self):
        trial = p.Lifetime(SMALL, SEED, "cpu")
        brain = trial.engine.groups[p.GROUP].controller
        bank, shared = separate(trial.founders)
        with self.assertRaises(ValueError):
            brain.initial(trial.layouts[p.GROUP], bank)
        with self.assertRaises(ValueError):
            RepertoireGenome.combine(trial.founders, shared)
        with self.assertRaises(ValueError):
            brain.initial(
                trial.layouts[p.GROUP],
                {**trial.founders, "selector.efferent": shared["efferent"][:1]},
            )
        with self.assertRaises(ValueError):
            InheritedChoice(scale=0)
        with self.assertRaises(ValueError):
            Yields(rich=1)

    def test_outcomes_hidden_until_extraction(self):
        trial = p.Lifetime(SMALL, SEED, "cpu")
        a, draws = trial.start(trial.founders, 2, "poor")
        b, _ = trial.start(trial.founders, 2, "rich")
        ever = torch.zeros_like(a.fields["alternative"], dtype=torch.bool)
        for i in range(12):
            left, right = (trial.engine(z, stream=draws.at(i)) for z in (a, b))
            x, y = (z.records[p.GROUP] for z in (left, right))
            self.assertEqual(set(x.observations), {"sample", "intake"})
            image = x.observations["sample"]
            self.assertTrue(torch.equal(image, y.observations["sample"]))
            self.assertTrue(
                torch.equal(
                    x.signals["probability"][~ever], y.signals["probability"][~ever]
                )
            )
            used = x.actions["band"]
            self.assertTrue(torch.equal(used[~ever], y.actions["band"][~ever]))
            self.assertTrue(torch.equal(used, x.signals["index"]))
            best = image.amax(-2).gather(-1, used[..., None]).squeeze(-1)
            self.assertTrue(torch.equal(x.events["amount"], best))
            changed = x.events["alternative"]
            expected = 0.05 + torch.where(changed, 0.3, 1.6) * best
            self.assertTrue(torch.equal(x.events["received"], expected))
            equal = x.events["received"] == y.events["received"]
            self.assertTrue(torch.equal(equal[~ever], ~changed[~ever]))
            ever |= changed
            a, b = left.state, right.state
        self.assertTrue(ever.any())

    def test_schedule_timing_and_drift(self):
        trial = p.Lifetime(SMALL, SEED, "cpu")
        states = {arm: trial.start(trial.founders, 3, arm)[0].fields for arm in p.ARMS}
        self.assertTrue(
            torch.equal(states["rise"]["opening"], states["fall"]["closing"])
        )
        for k, v in states["rise"].items():
            self.assertTrue(torch.equal(v, states["drift"][k]))
        when = states["rise"]["opening"]
        self.assertTrue(((when == 0) | ((when >= 12) & (when <= 52))).all())
        self.assertTrue((states["fixed"]["opening"] == 0).all())
        self.assertTrue(((states["fixed"]["closing"] == 64) <= (when > 0)).all())

    def test_inheritance_copies_only_bank_and_genes(self):
        trial = p.Lifetime(replace(SMALL, changes=0), SEED, "cpu")
        state, draws = trial.start(trial.founders, 0, "rise")
        _, trace = trial.segment(state, draws, p.TICKS)
        for arm in ("rise", "drift"):
            offspring, parents, measured = trial.generation(trial.founders, 0, arm)
            totals = trace[..., 0].sum(0)
            weights = totals if arm == "rise" else torch.ones_like(totals)
            quantiles = RandomStream(state.seed, "cpu", "birth", "parent").uniform(
                *weights.shape
            )
            self.assertTrue(torch.equal(parents, choose_parents(weights, quantiles)))
            self.assertTrue(torch.equal(measured[:, 0], totals.mean(1)))
            newborn, _ = trial.start(offspring, 1, arm)
            for k, v in trial.founders.items():
                self.assertTrue(torch.equal(offspring[k], gather(v, parents)))
            for x in newborn.groups[p.GROUP].memory.values():
                self.assertFalse(x.any())

    def test_archive_and_repeat(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            options = {"seeds": p.SEEDS[:1], "arms": ("fall",), "design": SMALL}
            p.study(path, **options)
            p.study(path, **options, audit=True)
            p.study(path, **options, reproduce=True)
            cohort = load(next(path.glob("fall-*.gz")))["cohort"]
            cohort["history"][-1]["founders"][0] = 0
            with self.assertRaises(ValueError):
                p.validate(cohort, "fall", p.SEEDS[0], SMALL)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_capture_preserves_physics_choices_mutations_and_ancestry(self):
        eager = p.evolve("rise", SEED, design=SMALL, device="cuda")
        graph = p.evolve("rise", SEED, design=SMALL, device="cuda", capture=8)
        self.assertEqual(eager, graph)
