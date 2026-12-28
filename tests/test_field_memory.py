import unittest
from dataclasses import replace

import torch

from alife.experiments.channels import PATHS
from alife.experiments.field_memory import metrics, pack, probe, unpack
from alife.experiments.origin import Design, evolve, founders
from alife.habitats.signaling import GROUP, build
from alife.learning.signaling import ClearingCourse, Schedule


class StoredTraces(unittest.TestCase):
    def setUp(self):
        self.design = Design(worlds=3, population=8, generations=10, interval=5)
        self.cfg, self.brain, self.genome = self.design.setup("isolation")

    def test_all_sensory_paths_match_full_simulation(self):
        for self_access, external in PATHS.values():
            cfg = replace(self.cfg, isolated=not external)
            sim = build(
                cfg, self.brain, genome=self.genome, sense_own=self_access, debug=True
            )
            state = sim.start(28, seed=7123)
            plan = Schedule(
                **{k: state.fields[k] for k in ("first", "offers", "effect")}
            )
            reference = ClearingCourse(cfg, "cpu").run(
                self.brain,
                plan,
                None,
                inherited=state.groups[GROUP].genes,
                sense_own=self_access,
                diagnostics=True,
            )
            for t in range(cfg.steps):
                step = sim(state)
                record = step.records[GROUP]
                torch.testing.assert_close(
                    record.observations,
                    {k: v[t] for k, v in reference.measurements.items()},
                )
                torch.testing.assert_close(
                    record.actions, {k: v[t] for k, v in reference.decisions.items()}
                )
                state = step.state

    def test_blocking_neighbor_path_matches_previous_isolation_condition(self):
        a, ra = evolve(self.design, "isolation", 714)
        b, rb = evolve(self.design, "siblings", 714, sense_own=True, transmission=False)
        torch.testing.assert_close(a, b, rtol=0, atol=0)
        self.assertEqual(ra["history"], rb["history"])
        self.assertTrue(rb["sense_own"])
        self.assertFalse(rb["transmission"])

    def test_crossover_and_archive(self):
        genes = founders(self.design, "isolation", 7111)
        answers = probe(self.brain, self.cfg, genes)
        recovered = unpack(pack(answers))
        torch.testing.assert_close(answers, recovered)
        outcome = metrics(recovered)
        for a, b, c in zip(
            outcome["private_effect"],
            outcome["scent_effect"],
            outcome["intact"],
            strict=True,
        ):
            self.assertEqual(a + b, 2 * c - 1)
        recovered["switch_private"][0, 0, 0].logical_not_()
        with self.assertRaises(ValueError):
            metrics(recovered)
