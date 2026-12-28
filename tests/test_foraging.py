"""A refusal changes travel. Only a real opening can change stock or write a mark."""

import unittest

import torch

from alife.core import Layout, RandomStream, gather
from alife.experiments.foraging import (
    BODIES,
    GROUP,
    Intervention,
    Life,
    build,
    destination,
    evaluate,
    observe,
    reduce,
    restrict,
)
from alife.habitats.regions import Deposits
from alife.neural.appraisal import Appraisal
from alife.neural.sites import at_site
from alife.spatial import Box, Grid


class PhysicalTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(208)
        self.brain = Appraisal(mode="grounded")
        self.cfg = Life(worlds=32, steps=12, noise=0.0)

    def test_marks_and_consequences_travel_together(self):
        for kind in BODIES:
            states = [
                build(self.brain, kind, flag, self.cfg).start(5, seed=63)
                for flag in ("usual", "shuffled")
            ]
            left, right = states
            torch.testing.assert_close(
                left.groups[GROUP].body, right.groups[GROUP].body
            )
            for attr in ("stock", "ceiling"):
                torch.testing.assert_close(left.fields[attr], right.fields[attr])

            def canonical(s):
                marks = s.fields["texture"].view(5, -1, 6)
                effects = s.fields["yield"].view(5, -1, 1)
                return gather(
                    torch.cat([marks, effects], -1), marks[..., 0].argsort(-1)
                )

            torch.testing.assert_close(canonical(left), canonical(right))
            self.assertFalse(torch.equal(left.fields["yield"], right.fields["yield"]))

    @torch.no_grad()
    def test_every_body_touches_the_visible_mark_without_seeing_its_effect(self):
        for kind in BODIES:
            e = build(self.brain, kind, "usual", self.cfg, debug=True)
            state = e.start(self.cfg.worlds, seed=726)
            swap = state.clone()
            swap.fields["yield"] = 1 - swap.fields["yield"]
            step = e(state)
            a, b = step.records[GROUP], e(swap).records[GROUP]
            self.assertEqual(set(a.observations), {"sites", "feedback"})
            torch.testing.assert_close(a.observations, b.observations)
            torch.testing.assert_close(a.actions, b.actions)
            torch.testing.assert_close(a.events["gain"], b.events["harm"])
            choice = a.actions["intake"]
            opened = choice != 0
            self.assertTrue(opened.any() and (~opened).any())
            dest = destination(e.habitat, state, a.intents)
            observed = at_site(a.observations["sites"], (choice - 1).clamp_min(0))
            target = gather(state.fields["texture"].view(self.cfg.worlds, -1, 6), dest)
            torch.testing.assert_close(observed[opened], target[opened])
            body = step.state.groups[GROUP].body
            place = "node" if kind == "graph" else "position"
            same = (choice == 0) | (kind == "rooted")
            torch.testing.assert_close(
                body[place][same], state.groups[GROUP].body[place][same]
            )
            if kind != "rooted":
                actual = (
                    body["node"]
                    if kind == "graph"
                    else e.habitat.grid.cell_index(body[place])
                )
                torch.testing.assert_close(actual, dest)
            cost = (
                self.cfg.maintenance
                + self.cfg.movement * (opened & (kind != "rooted")).float()
            )
            torch.testing.assert_close(
                body["energy"], self.cfg.initial - cost + a.events["net"]
            )
            torch.testing.assert_close(a.events["received"], opened.float())
            self.assertFalse(body["feedback"][~opened].any())

    def test_all_refusing_policy_spends_energy_and_dies(self):
        cfg = Life(worlds=4, steps=9, initial=0.5, maintenance=0.125)
        with torch.no_grad():
            self.brain.intake.weight.zero_()
            self.brain.intake.bias.fill_(-1000.0)
        for kind in BODIES:
            e = build(self.brain, kind, "usual", cfg, debug=True)
            data = observe(e, cfg)
            self.assertTrue(data["alive"].eq(4).all())
            self.assertTrue(data["longest_refusal"].eq(4).all())
            for key in (
                "gain",
                "harm",
                "survived",
                "visited",
                "triples",
                "intake",
                "eligible",
            ):
                self.assertFalse(data[key].any())
            self.assertEqual(
                reduce({k: v.tolist() for k, v in data.items()}, cfg)["refusal"], 1
            )

    def test_addresses_wrap_and_align_with_samples(self):
        grid = Grid(Box((2.0, 3.0), True), (2, 3))
        x = torch.tensor([[[[-0.2, 0.1], [2.2, 4.8]], [[0.99, -0.3], [1.0, 2.0]]]])
        ind = grid.cell_index(x)
        torch.testing.assert_close(ind, torch.tensor([[[3, 1], [2, 5]]]))
        values = torch.arange(6).reshape(1, 2, 3, 1)
        torch.testing.assert_close(
            ind, grid.sample(values, x, linear=False).squeeze(-1)
        )
        with self.assertRaises(ValueError):
            Deposits().generate(
                Layout(1, 1, torch.device("cpu")), (7,), RandomStream(1, "cpu")
            )

    def test_restriction_requires_one_return_tip_and_an_alternative(self):
        sites = torch.tensor(
            [
                [[1, 2, 3]],
                [[1, 1, 3]],
                [[1, 2, 2]],
                [[0, 2, 3]],
                [[1, 2, 3]],
                [[1, 2, 3]],
            ]
        )
        earlier = torch.tensor([[1], [1], [1], [1], [-1], [1]])
        last = torch.tensor([[2], [2], [2], [2], [2], [1]])
        elig, back, other = restrict(sites, earlier, last, RandomStream(3, "cpu"))
        self.assertEqual(elig[:, 0].tolist(), [True, False, False, False, False, False])
        self.assertEqual(sites[back].tolist(), [1])
        self.assertEqual(sites[other].tolist(), [3])

    @torch.no_grad()
    def test_actual_action_enters_memory_after_intervention(self):
        actor = Intervention(self.brain, "no_return")
        layout = Layout(128, 1, torch.device("cpu"))
        mem = actor.initial(layout, {})
        obs = {"sites": torch.randn(128, 1, 4, 6), "feedback": layout.zeros(2)}
        original = actor(obs, mem, {}, RandomStream(7, "cpu"))
        actor.blocked = torch.zeros(128, 1, 4, dtype=torch.bool)
        actor.blocked[..., 1] = True
        after = actor(obs, mem, {}, RandomStream(7, "cpu"))
        self.assertTrue(original.actions["intake"].eq(2).any())
        self.assertFalse(after.actions["intake"].eq(2).any())
        raw = original.signals["probability"].clone()
        raw[..., 2] = 0
        torch.testing.assert_close(
            after.signals["probability"], raw / raw.sum(-1, keepdim=True)
        )
        replay = self.brain.step(obs, mem, forced=after.actions["intake"])
        torch.testing.assert_close(after.memory, replay.memory)
        self.assertFalse(
            torch.equal(original.memory["previous"], after.memory["previous"])
        )

    def test_fixed_pool_unchanged_and_audit_rejects_impossible_ledger(self):
        brain = Appraisal(mode="fixed")
        record = evaluate(brain, "walker", "usual", self.cfg, "cpu")
        self.assertEqual(record, evaluate(brain, "walker", "clamp", self.cfg, "cpu"))
        reduce(record, self.cfg)
        for key in ("survived", "longest_refusal", "gain", "visited", "reversals"):
            with self.assertRaises(ValueError):
                reduce({**record, key: [500] * self.cfg.worlds}, self.cfg)

    def test_repeated_lives_do_not_retain_a_motor_mask(self):
        e = build(self.brain, "walker", "no_return", self.cfg, debug=True)
        first = observe(e, self.cfg)
        torch.testing.assert_close(first, observe(e, self.cfg))
        self.assertGreater(int(first["eligible"].sum()), 0)


if __name__ == "__main__":
    unittest.main()
