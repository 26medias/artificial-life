import unittest
from dataclasses import replace

import torch

from alife.core import Engine, Organism, SensorArray
from alife.habitats import Anchor, Budget, Landscape, Thruster
from alife.spatial import Box, Grid, circle
from alife.spatial.sensors import Internal, Panorama, Receptors
from examples import hopper
from examples.transfer import LocalResponse, build


def energy(state):
    return state.fields["stock"].flatten(1).sum(1) + sum(
        p.body["energy"].sum(1) for p in state.groups.values()
    )


class HabitatTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_first_hop_in_the_build_guide(self):
        first, empty = hopper.compare()
        self.assertEqual(first["sites"], [9, 10, 11, 12, 13])
        self.assertEqual((first["start"], first["end"], empty["end"]), (11, 10, 11))
        self.assertEqual(first["start"], empty["start"])
        stock = first["food"].copy()
        stock[first["choice"]] = 0
        self.assertEqual(stock, empty["food"])
        self.assertAlmostEqual(first["weights"][1], 0.86, places=4)
        for step in (first, empty):
            self.assertEqual(step["sites"][step["choice"]], step["end"])
            self.assertEqual(step["choice"], step["food"].index(max(step["food"])))
            self.assertAlmostEqual(step["intake"], 0.0161)
            self.assertAlmostEqual(step["cost"], 0.005)
            self.assertAlmostEqual(step["remaining"], 0.5111)

    def test_same_policy_budget_balances_across_bodies(self):
        for kind in ["thrust", "network", "rotor", "anchored", "volume"]:
            with self.subTest(kind=kind):
                engine = build(kind, capacity=8, founders=5, debug=True).double()
                engine.habitat.budget = Budget(
                    founder_energy=0.91, lifespan=12, mature=1
                )
                state = engine.start(3, seed=1)
                born = dead = 0
                for _ in range(24):
                    step = engine(state)
                    rec = step.records["population"]
                    old = state.groups["population"]
                    current = step.state.groups["population"]
                    incoming = (
                        engine.habitat.replenish(state.fields) - state.fields["stock"]
                    )
                    loss = rec.events["lost"].sum(1)
                    torch.testing.assert_close(
                        energy(step.state),
                        energy(state) + incoming.flatten(1).sum(1) - loss,
                        atol=1e-9,
                        rtol=1e-9,
                    )
                    if kind == "network":
                        self.assertEqual(rec.intents["move"].dtype, torch.bool)
                    if kind == "anchored":
                        survivors = old.alive & ~rec.died
                        torch.testing.assert_close(
                            old.body["position"][survivors],
                            current.body["position"][survivors],
                        )
                    state = step.state
                    born += rec.newborn.sum()
                    dead += rec.died.sum()
                self.assertGreater(int(born), 0)
                self.assertGreater(int(dead), 0)
                self.assertEqual(int(current.size.sum()), 15 + int(born - dead))

    def test_mixed_worlds_and_populations(self):
        for device in ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]:
            with self.subTest(device=device):
                grid = Grid(Box((4.0, 4.0), periodic=True), (9, 9))
                dirs = circle(8)

                def form(body, n, grid=grid, dirs=dirs):
                    sensors = SensorArray(
                        local=Receptors(grid, "stock", dirs * 0.22),
                        internal=Internal("energy"),
                        eye=Panorama(grid.box, dirs, 1.2),
                    )
                    return Organism(n, sensors, LocalResponse(), body)

                habitat = Landscape(grid, {"rooted": 3, "mobile": 2})
                engine = Engine(
                    habitat,
                    {"rooted": form(Anchor(), 4), "mobile": form(Thruster(dirs), 5)},
                ).to(device)
                s = engine.start(8, seed=432)
                # Modify only world 3. No observation, transition or allocation in
                # another batch row should move.
                other = s.clone()
                other.fields["stock"][3] = 0
                other.fields["ceiling"][3] = 0
                for _ in range(12):
                    a, b = engine(s), engine(other)
                    s, other = a.state, b.state
                keep = [0, 1, 2, 4, 5, 6, 7]
                for name in s.groups:
                    stock = s.groups[name].body["energy"]
                    altered = other.groups[name].body["energy"]
                    torch.testing.assert_close(stock[keep], altered[keep])
                    self.assertNotEqual(stock[3].sum().item(), altered[3].sum().item())
                    image = a.records[name].observations["eye.material"]
                    self.assertEqual(
                        image.shape, (8, engine.groups[name].capacity, 8, 1)
                    )
                    self.assertTrue(image.isfinite().all())

    def test_starvation_and_empty_populations(self):
        engine = build("thrust", capacity=4, founders=1)
        state = engine.start(6)
        state = replace(
            state, fields={key: value * 0 for key, value in state.fields.items()}
        )
        for _ in range(144):
            state = engine(state).state
        self.assertFalse(state.groups["population"].alive.any())
        self.assertEqual(energy(state).sum().item(), 0.0)

    def test_no_hidden_ground_truth_for_controller(self):
        engine = build("network")
        a = engine.start(12)
        b = a.clone()
        b.fields["ceiling"] *= 0
        x = engine(a).records["population"]
        y = engine(b).records["population"]
        self.assertEqual(set(x.observations), {"local.samples", "internal.energy"})
        for k, v in x.actions.items():
            torch.testing.assert_close(v, y.actions[k])


if __name__ == "__main__":
    unittest.main()
