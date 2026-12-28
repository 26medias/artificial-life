import unittest
from dataclasses import replace

import torch

from alife.core import Controller, Decision, Engine, Genome, Organism, Trait
from alife.habitats.basin import (
    Basin,
    Membrane,
    OpenField,
    Physique,
    Senses,
    Surroundings,
)
from alife.habitats.resource import Budget
from alife.neural.navigation import Navigation, Navigator


class Constant(Controller):
    def __init__(self, move=(0.0, 0.0), opening=0.0, pump=0.0, emit=(0.0, 0.0)):
        super().__init__()
        self.move, self.opening, self.pump, self.emit = move, opening, pump, emit

    def forward(self, observations, memory, genes, rng):
        x = observations["energy"]

        def expand(v):
            return x.new_tensor(v).expand(*x.shape, -1)

        return Decision(
            {
                "thrust": expand(self.move),
                "open": torch.full_like(x, self.opening),
                "pump": torch.full_like(x, self.pump),
                "emit": expand(self.emit),
            },
            {},
            {},
        )


def system(cfg, actors, *, n=1, count=None, senses=None):
    groups = {
        key: Organism(
            n,
            Surroundings(cfg, senses or Senses()),
            controller,
            Membrane(cfg, form, material=skin),
        )
        for key, (controller, form, skin) in actors.items()
    }
    return Engine(
        OpenField(cfg, dict.fromkeys(actors, n if count is None else count)),
        groups,
        debug=True,
    )


class BasinTests(unittest.TestCase):
    def setUp(self):
        self.cfg = Basin(
            cells=12,
            channels=2,
            budget=Budget(founder_energy=2.0, capacity=4.0, reproduce=False),
        )
        self.form = Physique(
            basal=0.0, work=0.0, extract=0.8, offer=0.4, release=0.7, refractory=2
        )

    def test_simultaneous_transfers_reach_other_body_only_and_allow_recovery(self):
        sim = system(
            self.cfg,
            {
                "a": (Constant(pump=-1.0), self.form, [1.0, 0.0]),
                "b": (Constant(pump=1.0), self.form, [0.0, 1.0]),
            },
        )
        state = sim.start(2, seed=124)
        a = state.groups["a"].body
        b = state.groups["b"].body
        b["position"][0] = a["position"][0] + 0.02
        b["position"][1] = a["position"][1] + 1.0
        step = sim(state)
        x, y = step.state.groups["a"].body, step.state.groups["b"].body
        torch.testing.assert_close(x["energy"], torch.tensor([[0.8], [2.0]]))
        torch.testing.assert_close(y["energy"], torch.tensor([[3.08], [2.0]]))
        torch.testing.assert_close(x["feedback"][0, 0], torch.tensor([0.0, 0.8]))
        torch.testing.assert_close(y["feedback"][0, 0], torch.tensor([1.08, 0.0]))
        torch.testing.assert_close(x["last_touch"][0, 0], b["material"][0, 0])
        self.assertFalse(x["last_touch"][1].any())
        for _ in range(2):
            step = sim(step.state)
            self.assertFalse(step.records["a"].events["paid"].any())
        last = sim(step.state)
        self.assertTrue(last.records["a"].died[0, 0])
        self.assertAlmostEqual(
            float(last.records["a"].events["paid"][0, 0]), 0.8, places=6
        )

    def test_starvation_with_positive_intake_and_unpaid_maintenance(self):
        cfg = replace(self.cfg, growth=0)
        sim = system(
            cfg,
            {
                "a": (
                    Constant(opening=1.0),
                    replace(self.form, basal=0.025, aperture=0.1),
                    [1.0, 0.0],
                )
            },
        )
        state = sim.start(3, seed=1351)
        state.groups["a"].body["energy"][:, 0] = torch.tensor([0.010, 0.010, 0.1])
        state.fields["stock"][0] = 0.005
        state.fields["stock"][1:] = 0.040
        step = sim(state)
        record = step.records["a"]
        torch.testing.assert_close(
            record.died[:, 0], torch.tensor([True, False, False])
        )
        torch.testing.assert_close(
            record.events["food"][:, 0], torch.tensor([0.005, 0.040, 0.040])
        )
        torch.testing.assert_close(
            record.events["spent"][:, 0], torch.tensor([0.015, 0.025, 0.025])
        )
        torch.testing.assert_close(
            step.state.groups["a"].body["energy"][:, 0],
            torch.tensor([0.0, 0.025, 0.115]),
        )
        torch.testing.assert_close(record.events["lost"], record.events["spent"])

    def test_pair_records_are_private_to_measurement_and_use_old_slots(self):
        sim = system(
            self.cfg,
            {
                "z": (Constant(pump=-1.0), self.form, [1.0, 0.0]),
                "a": (Constant(pump=1.0), self.form, [0.0, 1.0]),
            },
            n=3,
            count=2,
        )
        state = sim.start(2, seed=225)
        for pop in state.groups.values():
            pop.body["position"][pop.alive] = 1.0
        state.groups["z"].body["energy"][0, 0] = 0.1
        state.groups["z"].age[0, 0] = self.cfg.budget.lifespan - 1
        plain = sim(state)
        sim.habitat.record_pairs = True
        traced = sim(state)
        self.assertTrue(traced.records["z"].died[0, 0])
        torch.testing.assert_close(
            plain.state.tensors(), traced.state.tensors(), rtol=0, atol=0
        )
        self.assertEqual(
            sim.habitat.partner_slices(state), {"a": slice(0, 3), "z": slice(3, 6)}
        )
        for key in ("a", "z"):
            a, b = plain.records[key], traced.records[key]
            torch.testing.assert_close(a.observations, b.observations)
            torch.testing.assert_close(a.actions, b.actions)
            for name in ("contacts", "paid", "received"):
                pair = name + "_by_slot"
                self.assertNotIn(pair, a.events)
                self.assertNotIn(pair, b.observations)
                torch.testing.assert_close(b.events[pair].sum(-1), b.events[name])

        def join(name):
            return torch.cat(
                [traced.records[k].events[name + "_by_slot"] for k in ("a", "z")], 1
            )

        paid, touch = join("paid"), join("contacts")
        torch.testing.assert_close(paid.transpose(1, 2), join("received"))
        torch.testing.assert_close(paid[0, 3].sum(), torch.tensor(0.1))
        self.assertFalse(touch.diagonal(dim1=1, dim2=2).any())
        self.assertTrue(touch[0, 3, 0])
        self.assertFalse(touch[..., [2, 5]].any())
        self.assertFalse(touch[:, [2, 5]].any())
        self.assertFalse(paid[~touch].any())

    def test_earned_energy_can_pay_metabolism_but_cannot_be_sent_back(self):
        sim = system(
            self.cfg,
            {
                "a": (Constant(pump=-1.0), self.form, [1.0, 0.0]),
                "b": (Constant(pump=-1.0), replace(self.form, basal=0.20), [0.0, 1.0]),
            },
        )
        state = sim.start(1, seed=131)
        a, b = state.groups["a"].body, state.groups["b"].body
        b["position"][:] = a["position"] + 0.01
        b["energy"].fill_(0.05)
        step = sim(state)
        flow = step.records["b"].events
        self.assertEqual(float(flow["paid"]), 0)
        self.assertAlmostEqual(float(flow["earned"]), 0.36, places=6)
        self.assertAlmostEqual(float(flow["spent"]), 0.20, places=6)
        self.assertAlmostEqual(
            float(step.state.groups["b"].body["energy"]), 0.21, places=6
        )

    def test_sensory_boundary_and_delayed_learning(self):
        cfg = replace(self.cfg, channels=6)
        agent = Navigator(Navigation(), greedy=True)
        sim = system(
            cfg,
            {
                "a": (agent, self.form, [0.0] * 6),
                "b": (Constant(pump=1.0), self.form, [0.5] * 6),
            },
        )
        state = sim.start(4, seed=456)
        a = state.groups["a"].body
        b = state.groups["b"].body
        b["position"][:] = a["position"] + 0.01
        other = state.clone()
        other.groups["b"].body["recovery"].fill_(2)
        other.groups["b"].body["energy"] *= 0.7
        with torch.inference_mode():
            x, y = sim(state), sim(other)
            torch.testing.assert_close(
                x.records["a"].observations, y.records["a"].observations
            )
            torch.testing.assert_close(x.records["a"].actions, y.records["a"].actions)
            self.assertTrue(x.records["a"].events["injury"].gt(0).all())
            self.assertFalse(y.records["a"].events["injury"].any())
            self.assertFalse(x.state.groups["a"].memory["occupied"].any())
            self.assertTrue(sim(x.state).state.groups["a"].memory["occupied"].any())
            self.assertFalse(sim(y.state).state.groups["a"].memory["occupied"].any())

    def test_surrounding_fields_and_occlusion(self):
        sim = system(
            self.cfg,
            {
                k: (Constant(), self.form, v)
                for k, v in [("a", [0.0, 0.0]), ("b", [1.0, 0.0]), ("c", [0.0, 1.0])]
            },
        )
        state = sim.start(1, seed=19)
        state.fields["odor"][..., 0] = 0.35
        for i, k in enumerate(("a", "b", "c")):
            state.groups[k].body["position"][0, 0] = torch.tensor([1.0 + 0.4 * i, 1.0])
        x = sim(state).records["a"].observations
        torch.testing.assert_close(x["spectrum"][0, 0, 0], torch.tensor([1.0, 0.0]))
        self.assertFalse(x["spectrum"][..., 1].any())
        torch.testing.assert_close(
            x["odor"][..., 0], torch.full_like(x["odor"][..., 0], 0.35)
        )
        self.assertFalse(
            {"position", "id", "type", "other_energy", "contact_index"} & x.keys()
        )
        state.groups["b"].body["position"][0, 0, 1] += 0.5
        y = sim(state).records["a"].observations
        self.assertTrue(y["spectrum"][..., 1].any() and y["spectrum"][..., 0].any())

    def test_swept_contact_records_relative_motion_without_position(self):
        sim = system(
            self.cfg,
            {
                "a": (
                    Constant((1.0, 0.0)),
                    replace(self.form, speed=0.15, radius=0.01),
                    [1.0, 0.0],
                ),
                "b": (
                    Constant((-1.0, 0.0), pump=1.0),
                    replace(self.form, speed=0.12, radius=0.01),
                    [0.0, 1.0],
                ),
            },
            senses=Senses(measure_speed=True, speed_zero=0.1, speed_scale=0.02),
        )
        state = sim.start(1, seed=853)
        for i, k in enumerate(("a", "b")):
            state.groups[k].body["position"][0, 0] = torch.tensor([0.2 * i, 0.0])
        x = sim(state)
        self.assertEqual(float(x.records["a"].events["contacts"][0, 0]), 1)
        torch.testing.assert_close(
            x.state.groups["a"].body["impact"][0, 0], torch.tensor([-0.27, 0.0])
        )
        y = sim(x.state)
        torch.testing.assert_close(
            y.records["a"].observations["last_touch"][0, 0],
            torch.tensor([0.0, 1.0, 1.0, 1.0]),
        )
        self.assertFalse(y.records["a"].events["contacts"].any())

    def test_conservation_with_shared_stock_cooldowns_birth_and_death(self):
        cfg = replace(
            self.cfg,
            budget=Budget(
                founder_energy=1.0,
                capacity=1.3,
                mature=1,
                lifespan=13,
                birth_at=0.85,
                transfer=0.35,
            ),
            capacity=0.9,
            dispersion=0.2,
        )
        donor = replace(
            self.form,
            basal=0.01,
            work=0.002,
            aperture=0.3,
            emission_cost=0.005,
            pump_cost=0.01,
        )
        sim = system(
            cfg,
            {
                "a": (Constant((0.5, 0.2), 1.0, -0.25, (0.3, 0.1)), donor, [1.0, 0.0]),
                "b": (Constant((-0.5, 0.1), 1.0, 0.4, (0.0, 0.8)), donor, [0.0, 1.0]),
            },
            n=5,
            count=3,
        )
        state = sim.start(6, seed=559)
        totals = [0, 0, 0.0]

        def sum_energy(s):
            return sum(p.body["energy"].sum(-1) for p in s.groups.values())

        for _ in range(32):
            initial = sim.habitat.replenish(state.fields).flatten(1).sum(
                1
            ) + sum_energy(state)
            step = sim(state)
            after = step.state
            final = after.fields["stock"].flatten(1).sum(1) + sum_energy(after)
            loss = sum(r.events["lost"].sum(1) for r in step.records.values())
            torch.testing.assert_close(initial, final + loss)
            prior = state.fields["odor"].sum((1, 2))
            release = sum(r.intents["release"].sum(1) for r in step.records.values())
            torch.testing.assert_close(
                after.fields["odor"].sum((1, 2)), (prior + release) * (1 - cfg.decay)
            )
            for k, r in step.records.items():
                totals[0] += int(r.newborn.sum())
                totals[1] += int(r.died.sum())
                totals[2] += float(r.events["paid"].sum())
                self.assertFalse(after.groups[k].body["feedback"][r.newborn].any())
                torch.testing.assert_close(
                    after.groups[k].body["energy"][r.newborn],
                    torch.full_like(
                        after.groups[k].body["energy"][r.newborn], cfg.budget.transfer
                    ),
                )
            state = after
        self.assertGreater(min(totals), 0)

    def test_heritable_material_and_physical_bounds(self):
        with self.assertRaises(ValueError):
            Basin(side=0.45)
        with self.assertRaises(ValueError):
            Membrane(self.cfg, Physique(speed=0.7))
        with self.assertRaises(ValueError):
            Surroundings(self.cfg, Senses(reach=3.0))
        genome = Genome(material=Trait(0.4, shape=(2,)), trace=Trait(0.05, shape=(2,)))
        sim = Engine(
            OpenField(self.cfg, {"a": 2}),
            {
                "a": Organism(
                    3,
                    Surroundings(self.cfg),
                    Constant(),
                    Membrane(self.cfg, self.form),
                    genome,
                )
            },
        )
        state = sim.start(4, seed=87)
        torch.testing.assert_close(
            state.groups["a"].body["material"], state.groups["a"].genes["material"]
        )
        out = sim(state)
        torch.testing.assert_close(
            out.records["a"].intents["release"], state.groups["a"].genes["trace"]
        )
        self.assertFalse(out.records["a"].observations["energy"][:, 2:].any())


if __name__ == "__main__":
    unittest.main()
