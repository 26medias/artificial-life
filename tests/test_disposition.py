import unittest

import torch

from alife.core import Layout
from alife.habitats import nursery as h
from alife.neural.disposition import Disposition, genome
from alife.neural.heredity import project_sites
from tests.test_risk import model


class OpticalPath(unittest.TestCase):
    def test_per_body_weights_apply_equally_to_arbitrary_local_sites(self):
        x = torch.arange(3 * 2 * 7 * 5, dtype=torch.float).reshape(3, 2, 7, 5)
        w = torch.arange(3 * 2 * 4 * 5, dtype=torch.float).reshape(3, 2, 4, 5)
        y = project_sites(x, w)
        for world in range(3):
            for slot in range(2):
                torch.testing.assert_close(
                    y[world, slot], x[world, slot] @ w[world, slot].T
                )
        order = [6, 1, 2, 3, 5, 4, 0]
        torch.testing.assert_close(y[:, :, order], project_sites(x[:, :, order], w))
        self.assertFalse(project_sites(torch.zeros_like(x), w).any())
        for bad in (w[:1], w[:, :1], w[..., 1:], w[0], w[:, :, :0]):
            with self.assertRaises(ValueError):
                project_sites(x, bad)

    @torch.inference_mode()
    def test_empty_projection_preserves_every_output_and_memory(self):
        brain = model()
        sim = h.build(Disposition(brain), genome(), founders=3, capacity=4, debug=True)
        plain = h.build(brain, founders=3, capacity=4, debug=True)
        left = sim.start(4, seed=257231)
        right = plain.start(4, seed=257231)
        left.groups[h.GROUP].genes["marker"].fill_(1)
        for _ in range(6):
            trial, original = sim(left), plain(right)
            a, b = trial.records[h.GROUP], original.records[h.GROUP]
            self.assertFalse(a.signals["offset"].any())
            self.assertEqual(set(a.signals), {*b.signals, "offset"})
            for k, v in b.signals.items():
                torch.testing.assert_close(a.signals[k], v, rtol=0, atol=0, msg=k)
            left, right = trial.state, original.state
            for name in ("memory", "body"):
                torch.testing.assert_close(
                    getattr(left.groups[h.GROUP], name),
                    getattr(right.groups[h.GROUP], name),
                    rtol=0,
                    atol=0,
                )
            torch.testing.assert_close(left.fields, right.fields, rtol=0, atol=0)

    @torch.inference_mode()
    def test_phenotype_changes_with_active_links_only_and_requires_light(self):
        agent = Disposition(model())
        sim = h.build(agent, genome(), founders=2, capacity=2, debug=True)
        state = sim.start(4, seed=257231)
        pop = state.groups[h.GROUP]
        base = sim(state).records[h.GROUP]
        pop.genes["marker"].fill_(1.25)
        quiet = sim(state).records[h.GROUP]
        torch.testing.assert_close(base.signals, quiet.signals, rtol=0, atol=0)
        pop.genes["connections"][:, 0].fill_(0.75)
        active = sim(state).records[h.GROUP]
        self.assertTrue(active.signals["offset"][:, 0].any())
        self.assertFalse(active.signals["offset"][:, 1].any())
        self.assertFalse(active.signals["recall"].any())
        self.assertFalse(torch.equal(active.signals["logits"], base.signals["logits"]))
        torch.testing.assert_close(
            active.signals["logits"][:, 1],
            base.signals["logits"][:, 1],
            rtol=0,
            atol=0,
        )
        links = pop.genes["connections"]
        fixed = Disposition(agent.brain, fixed=links)
        obs = active.observations
        masked = fixed.step(obs, pop.memory, intervention="no_vision")
        self.assertFalse(masked.signals["offset"].any())
        empty = {**obs, "spectrum": torch.zeros_like(obs["spectrum"])}
        blank = agent.step(empty, pop.memory, links=links)
        torch.testing.assert_close(masked.signals, blank.signals, rtol=0, atol=0)
        with self.assertRaises(ValueError):
            fixed(obs, pop.memory, pop.genes, None)
        with self.assertRaises(ValueError):
            agent.step(obs, pop.memory)
        with self.assertRaises(ValueError):
            agent.brain.step(obs, pop.memory, association_offset=links)

    @torch.inference_mode()
    def test_recall_can_be_interrupted_independently_of_inheritance(self):
        brain = model()
        layout = Layout(2, 1, torch.device("cpu"))
        light = layout.zeros(64, 6)
        light[:, :, 0, 0] = 1.0
        inputs = {
            "spectrum": light,
            "internal": layout.full(0.5, 2),
            "last_touch": light[:, :, 0],
            "feedback": layout.full(1.0, 2),
        }
        fixed = Disposition(brain, fixed=layout.full(-0.5, 3, 6))
        memory = fixed.initial(layout, {})

        def step(op):
            return fixed.step(inputs, memory, intervention=op)

        intact = step("intact")
        off = step("no_recall")
        self.assertTrue(intact.signals["recall"].any())
        self.assertFalse(off.signals["recall"].any())
        self.assertTrue(off.signals["offset"].any())
        for name in ("keys", "effects", "occupied"):
            self.assertTrue(torch.equal(intact.memory[name], off.memory[name]))
        unobserved = step("no_gland_recall")
        torch.testing.assert_close(unobserved.signals["levels"], off.signals["levels"])
        motor = step("no_motor_recall")
        torch.testing.assert_close(motor.signals["levels"], intact.signals["levels"])
        expected = fixed.step(
            inputs, memory, intervention="no_recall", levels=motor.signals["levels"]
        )
        torch.testing.assert_close(motor.signals["logits"], expected.signals["logits"])

    @torch.inference_mode()
    def test_families_inherit_mutations_on_both_paths_but_no_contact(self):
        agent = Disposition(model())
        sim = h.build(agent, genome(), founders=1, capacity=2)
        state = sim.start(96, seed=257231)
        state.fields["surfaces.active"].zero_()
        pop = state.groups[h.GROUP]
        pop.age[:, 0] = 7
        pop.body["reserves"][:, 0, 0] = 24
        pop.memory["occupied"][:, 0] = True
        for v in pop.genes.values():
            self.assertFalse(v.any())
            v[:, 0] = 0.7
        after = sim(state).state.groups[h.GROUP]
        self.assertTrue(after.parent[:, 1].eq(0).all())
        self.assertFalse(after.memory["occupied"][:, 1].any())
        for v in after.genes.values():
            self.assertTrue(v[:, 0].eq(0.7).all())
            self.assertGreater(int(v[:, 1].ne(0.7).sum()), 40)
            self.assertGreater(v[:, 1].eq(0.7).float().mean().item(), 0.85)
            self.assertTrue(v.abs().le(1.5).all())
        self.assertFalse(torch.equal(after.genes["connections"], after.genes["marker"]))
