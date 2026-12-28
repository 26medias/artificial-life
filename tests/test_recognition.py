import unittest
from dataclasses import replace

import torch

from alife.core import Layout, RandomStream
from alife.experiments import evaluate_recognition as garden
from alife.experiments import recognition as exp
from alife.experiments.recognition import (
    GROUP,
    LIMIT,
    Ecology,
    OffsetGenome,
    build,
    census,
    decompose,
)
from alife.habitats.regions import Deposits
from alife.neural.appraisal import Appraisal


class HabitatTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(631)
        self.cfg = Ecology(worlds=8, slots=6, reliability=1.0, switch=1.0)
        self.model = Appraisal(mode="fixed")

    @torch.inference_mode()
    def test_new_material_changes_no_earlier_consequence_and_adds_no_energy(self):
        for kind in ("walker", "rooted", "graph", "spatial"):
            stable, wash = [
                build(self.model, kind, k, self.cfg, debug=True) for k in (0.0, 1.0)
            ]
            state = stable.start(self.cfg.worlds, seed=643)
            fields = state.fields
            torch.testing.assert_close(fields["yield"], fields["chance"])
            a, b = stable(state), wash(state)
            x, y = a.records[GROUP], b.records[GROUP]
            self.assertEqual(set(x.observations), {"sites", "feedback"})
            torch.testing.assert_close(x.observations, y.observations)
            torch.testing.assert_close(x.events, y.events)
            torch.testing.assert_close(a.state.fields["stock"], b.state.fields["stock"])
            torch.testing.assert_close(a.state.fields["yield"], fields["yield"])
            torch.testing.assert_close(b.state.fields["yield"], 1 - fields["yield"])
            torch.testing.assert_close(a.state.fields["texture"], fields["texture"])
            self.assertFalse(torch.equal(b.state.fields["texture"], fields["texture"]))
            torch.testing.assert_close(a.state.fields["chance"], 1 - fields["chance"])

    def test_shuffled_chances_follow_their_effects(self):
        field = Deposits(reliable=1, shuffled=True, track_chance=True)
        values = field.generate(
            Layout(8, 1, torch.device("cpu")), (8, 4), RandomStream(10, "cpu")
        )
        torch.testing.assert_close(values["chance"], values["yield"])

    @torch.no_grad()
    def test_no_initial_policy_path_from_genes(self):
        sim = build(self.model, "walker", 0.2, self.cfg)
        start = sim.start(8, seed=214)
        modified = start.clone()
        for name in ("offset", "marker"):
            modified.groups[GROUP].genes[name] = LIMIT - start.groups[GROUP].genes[name]
        a, b = sim(start), sim(modified)
        torch.testing.assert_close(a.records[GROUP].signals, b.records[GROUP].signals)
        torch.testing.assert_close(a.records[GROUP].actions, b.records[GROUP].actions)
        for key in ("previous", "pool", "keys", "occupied"):
            torch.testing.assert_close(
                a.state.groups[GROUP].memory[key], b.state.groups[GROUP].memory[key]
            )
        self.assertFalse(
            torch.equal(
                a.state.groups[GROUP].memory["previous_key"],
                b.state.groups[GROUP].memory["previous_key"],
            )
        )

    @torch.no_grad()
    def test_silent_loci_never_change_actions_or_demography(self):
        engine = build(self.model, "graph", 0.3, self.cfg, express=False)
        states = [engine.start(6, seed=27) for _ in range(2)]
        states[1].groups[GROUP].genes["offset"].zero_()
        for _ in range(15):
            a, b = map(engine, states)
            torch.testing.assert_close(
                a.records[GROUP].actions, b.records[GROUP].actions
            )
            torch.testing.assert_close(
                a.state.groups[GROUP].uid, b.state.groups[GROUP].uid
            )
            torch.testing.assert_close(
                a.state.groups[GROUP].memory, b.state.groups[GROUP].memory
            )
            states = [a.state, b.state]

    @torch.no_grad()
    def test_food_energy_conserved_and_gene_change_explained(self):
        cfg = replace(
            self.cfg, initial=3.0, mature=1, birth_at=3.0, transfer=1.5, lifespan=12
        )
        for kind in ("walker", "graph"):
            sim = build(self.model, kind, 0.5, cfg, debug=True)
            state = sim.start(8, seed=89)
            births = 0
            for _ in range(40):
                before = state.groups[GROUP]
                stock = sim.habitat.habitat.replenish(state.fields)
                start = stock.flatten(1).sum(1) + before.body["energy"].sum(1)
                step = sim(state)
                r = step.records[GROUP]
                state = step.state
                after = state.groups[GROUP]
                end = state.fields["stock"].flatten(1).sum(1) + after.body[
                    "energy"
                ].sum(1)
                torch.testing.assert_close(start, end + r.events["lost"].sum(1))
                births += int(r.newborn.sum())
                self.assertFalse(after.memory["occupied"][r.newborn].any())
                self.assertFalse(after.memory["previous_key"][r.newborn].any())
                delta = (census(after) - census(before)) * (after.size[:, None] > 0)
                torch.testing.assert_close(decompose(before, after, r).sum(-1), delta)
            self.assertGreater(births, 0)

    def test_archive_keeps_last_living_cohort_even_after_total_extinction(self):
        # All individuals die at the first age boundary. No bid can win.
        cfg = replace(self.cfg, lifespan=1, ticks=5)
        setting = exp.Setting("walker", "low", 0.0)
        data = exp.population(self.model, setting, cfg)
        result = exp.validate(data, setting, cfg)
        self.assertEqual(result["survival"], 0)
        self.assertIsNone(result["living_offset"])
        self.assertEqual(result["time"], 1)
        self.assertEqual(result["archive_tick"], 0)
        self.assertEqual(result["archive_size"], cfg.slots)
        self.assertEqual(result["count"], 0)
        self.assertAlmostEqual(result["offset"], LIMIT / 2, places=7)
        self.assertEqual(data["last"]["tick"], [0] * cfg.worlds)
        data["change"][0][0][0] = 0.1
        with self.assertRaises(ValueError):
            exp.validate(data, setting, cfg)

    def test_conditional_garden_drops_regions_in_pairs(self):
        def sample(a, b, c):
            return {
                "time": [a] * garden.REPEATS
                + [b] * garden.REPEATS
                + [c] * garden.REPEATS
            }

        cases = {
            "stable": {
                "outcomes": {"stable": sample(30, 40, 50), "rapid": sample(60, 70, 80)}
            },
            "rapid": {
                "outcomes": {"stable": sample(20, 90, 40), "rapid": sample(61, 3, 85)}
            },
        }
        result = garden.paired_survivors(cases, torch.tensor([True, False, True]))
        self.assertEqual(result, {"worlds": 2, "stable": -10.0, "rapid": 3.0})
        result = garden.paired_survivors(cases, torch.zeros(3, dtype=torch.bool))
        self.assertEqual(result, {"worlds": 0, "stable": None, "rapid": None})

    def test_archive_checks_birth_and_death_balance(self):
        cfg = replace(self.cfg, ticks=7)
        case = exp.Setting("graph", "medium", 1.0)
        data = exp.population(self.model, case, cfg)
        exp.validate(data, case, cfg)
        data["history"][-1]["births"][1] += 1
        with self.assertRaises(ValueError):
            exp.validate(data, case, cfg)

    def test_sample_only_occupied_slots_and_match_survival_to_new_life(self):
        cfg = replace(self.cfg, slots=4, worlds=3)
        bank = {
            "last": {
                "tick": [3, 4, 6],
                "alive": [[False, True, False, False]] * 3,
                "values": [[[0.0, 0.0], [0.18, 0.95], [0.0, 0.0], [0.0, 0.0]]] * 3,
            }
        }
        genes = garden.sample(bank, cfg)
        for name, value in (("offset", 0.18), ("marker", 0.95)):
            torch.testing.assert_close(
                genes[name], torch.full((cfg.worlds * garden.REPEATS, 1), value)
            )
        record = garden.new_life(self.model, genes, cfg, 0.0)
        stats = garden.assay(record, cfg)
        self.assertLessEqual(stats["time"], garden.HORIZON)
        record["openings"][0] = garden.HORIZON + 1
        with self.assertRaises(ValueError):
            garden.assay(record, cfg)

    def test_unshifted_keys_match_original_controller(self):
        cfg = replace(self.cfg, slots=3)
        brain = build(self.model, "walker", 0, cfg).groups[GROUP].controller
        layout = Layout(8, 3, torch.device("cpu"))
        g = {"offset": layout.full(1.0)}
        previous = brain.initial(layout, g)
        other = self.model.initial(layout, g)
        obs = {"feedback": layout.zeros(2), "sites": layout.zeros(4, 6)}
        for t in range(5):
            obs["sites"] = torch.rand(8, 3, 4, 6)
            a = brain(obs, previous, g, RandomStream(34 + t, "cpu"))
            b = self.model(obs, other, g, RandomStream(34 + t, "cpu"))
            previous = a.memory
            other = b.memory
            torch.testing.assert_close(a.signals, b.signals, rtol=0, atol=0)
            torch.testing.assert_close(a.actions, b.actions)
            obs["feedback"][..., 0] = (a.actions["intake"] != 0).float()

    def test_matched_marker_distribution(self):
        genome = OffsetGenome(0.04)
        genes = genome.founders(
            Layout(4, 16, torch.device("cpu")), RandomStream(812, "cpu")
        )
        self.assertFalse(torch.equal(genes["offset"], genes["marker"]))
        torch.testing.assert_close(
            genes["offset"].sort(-1).values, genes["marker"].sort(-1).values
        )
        torch.testing.assert_close(genes["offset"].mean(1), torch.full((4,), LIMIT / 2))


if __name__ == "__main__":
    unittest.main()
