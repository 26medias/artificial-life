import unittest
from dataclasses import replace

import torch

from alife.core import Births, Genome, Resolution, Trait
from alife.experiments.evaluate_adaptation import retention
from alife.experiments.evaluate_adaptation import test_data as make_data
from alife.habitats.sampling import Carousel, Trial, assay
from alife.learning.sampling import rollout
from alife.neural.sites import SiteBrain, SiteSpec


class Succession(Carousel):
    """Replace a second individual with an offspring after a few exposures."""

    def forward(self, state, intents, rng):
        base = super().forward(state, intents, rng)
        if state.tick != 4:
            return base
        result = base.groups[self.name]
        active = result.survives.clone()
        active[:, 1] = False
        return Resolution(
            base.fields,
            {self.name: replace(result, survives=active, births=Births(active))},
        )


class EvaluationTests(unittest.TestCase):
    def test_inherited_bias_is_distinct_from_acquired_state(self):
        trial = Trial(steps=8)
        brain = SiteBrain(SiteSpec())
        sim = assay(brain, trial, slots=2, debug=True)
        sim.habitat = Succession(trial)
        sim.groups["subjects"].genome = Genome(
            plasticity=Trait(0.0, spread=0.4, shape=(1,))
        )
        state = sim.start(12, seed=1889)
        for _ in range(5):
            result = sim(state)
            state = result.state
        pop = state.groups["subjects"]
        self.assertTrue((pop.parent[:, 1] == pop.uid[:, 0]).all())
        self.assertTrue((pop.generation[:, 1] == 1).all())
        self.assertTrue(
            (pop.genes["plasticity"][:, 0] == pop.genes["plasticity"][:, 1]).all()
        )
        self.assertTrue(pop.memory["experienced"][:, 0].all())
        self.assertGreater(pop.memory["pool"][:, 0].sum().item(), 0)
        baseline = brain.initial(pop.layout(torch.float32), pop.genes)
        for k, t in pop.memory.items():
            torch.testing.assert_close(t[:, 1], baseline[k][:, 1], msg=k)
        self.assertFalse(pop.body["feedback"][:, 1].any())

    def test_reversal_and_scrambling(self):
        t = Trial(steps=8, noise=0.0, jitter=0, probability=1.0, sites=6)
        x, u = make_data(t, 64, "cpu", 1123)
        y, v = make_data(replace(t, scrambled=True), 64, "cpu", 1123)
        torch.testing.assert_close(x.effects, y.effects)
        torch.testing.assert_close(u, v)
        self.assertFalse(torch.equal(x.sites, y.sites))
        self.assertTrue(x.change.eq(4).all())
        index = (x.sites[4] == x.sites[0, ..., :1, :]).all(-1).long().argmax(-1)
        after = (
            x.effects[4]
            .gather(-2, index[..., None, None].expand(-1, -1, 1, 2))
            .squeeze(-2)
        )
        torch.testing.assert_close(after, 1 - x.effects[0, :, :, 0])

    def test_erasing_memory_erases_paired_preferences(self):
        for spec in [SiteSpec(), SiteSpec(modular=False)]:
            brain = SiteBrain(spec)
            results = retention(
                brain, 32, 65, "cpu", gaps=(0, 2, 4), intervention="reset"
            )
            for item in results.values():
                self.assertEqual(item["difference"], 0.0)
                self.assertEqual(item["paired_se"], 0.0)

    def test_zero_inherited_learning_rate(self):
        data, draws = make_data(Trial(steps=8), 40, "cpu", 598)
        brain = SiteBrain(SiteSpec())
        no_map = rollout(
            brain, data, draws, intervention="no_plasticity", diagnostics=True
        )
        minimal = rollout(
            brain,
            data,
            draws,
            genes={"plasticity": torch.full((40, 1, 1), -200.0)},
            diagnostics=True,
        )
        torch.testing.assert_close(no_map.signals, minimal.signals)
        torch.testing.assert_close(no_map.rewards, minimal.rewards)

    def test_no_cross_world_dependencies(self):
        data, draws = make_data(Trial(steps=8), 8, "cpu", 281)
        brain = SiteBrain(SiteSpec())
        first = rollout(brain, data, draws, diagnostics=True)
        data.sites[:, 2].neg_()
        data.effects[:, 2] = 1 - data.effects[:, 2]
        draws[:, 2] = 0.0
        second = rollout(brain, data, draws, diagnostics=True)
        for k, v in first.signals.items():
            torch.testing.assert_close(v[:, :2], second.signals[k][:, :2])
            torch.testing.assert_close(v[:, 3:], second.signals[k][:, 3:])


if __name__ == "__main__":
    unittest.main()
