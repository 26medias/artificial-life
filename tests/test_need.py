import unittest
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch

from alife.analysis import meals
from alife.core import Layout
from alife.experiments import need as n
from alife.habitats.current import Flow
from alife.learning.reserves import Life, batch

SMALL = n.e.Design(worlds=8, batches=2, probe=16, seed=188002, pairs=188001)


class Tracking(unittest.TestCase):
    def test_permutation_does_not_disguise_prior_contact(self):
        # At t=1 both labels still have the same birth tick but switched ports.
        # At t=3 the second source gets replaced.
        born = torch.tensor([[0, 0], [0, 0], [0, 0], [3, 0], [0, 3]])
        order = torch.tensor([[0, 1], [1, 0], [0, 1], [1, 0], [0, 1]])
        action = torch.tensor([2, 2, 0, 1, 0])
        seen = meals.sampled_before(born, order, action)
        self.assertEqual(
            seen.tolist(),
            [[False, False], [True, False], [True, True], [False, True], [True, True]],
        )
        with self.assertRaises(ValueError):
            meals.sampled_before(born, order * 0, action)

    def test_tracing_does_not_modify_the_data_available_to_a_policy(self):
        traced, draws, lanes = n.current(SMALL, 0)
        life, reference = batch(
            n.h.DEFAULT, n.h.MEAL, traced.flow.layout, SMALL.seed, 0
        )
        self.assertTrue(torch.equal(draws, reference))
        self.assertTrue(torch.equal(life.reserves, traced.reserves))
        self.assertEqual(
            set(vars(traced.flow)), {"surfaces", "consequences", "born", "regime"}
        )
        for k, x in vars(life.flow).items():
            self.assertTrue(torch.equal(x, getattr(traced.flow, k)))
        # A source's effect stays the same while its original material remains.
        order = lanes.argsort(-1)
        ages = life.flow.born.gather(-1, order)
        values = life.flow.consequences[..., 1].gather(-1, order)
        self.assertFalse(((values[1:] != values[:-1]) & (ages[1:] == ages[:-1])).any())

    def test_both_avoidable_and_unavoidable_deaths_are_counted(self):
        layout = Layout(4, 1, torch.device("cpu"))
        initial = torch.tensor([[[2.0, 8.0]], [[8.0, 4.0]], [[2.0, 4.0]], [[8.0, 8.0]]])
        effects = torch.tensor([0.0, 1.0]).expand(1, 4, 1, 1, 2)
        ages = torch.zeros(1, 4, 1, 1, dtype=torch.long)
        flow = Flow(
            layout.zeros(1, 6)[None],
            effects,
            ages,
            layout.zeros(dtype=torch.bool)[None],
        )
        acts = torch.tensor([0, 1, 1, 0]).view(1, 4, 1)
        stats = meals.ledger(Life(flow, initial), ages, acts, n.h.MEAL)
        table = torch.tensor(stats["table"])
        self.assertEqual(stats["ceiling"], 3)
        self.assertEqual(stats["lifetime"], 1)
        self.assertEqual(table[:, 0, 0, :, 3].sum(-1).tolist(), [0, 1, 1, 0])
        self.assertEqual(table[:, 0, 0, :, 2].sum(-1).tolist(), [0, 1, 1, 0])
        self.assertEqual(int(table[3, 0, 0, 2, 0]), 1)

    def test_all_table_entries_match_the_physics(self):
        transitions = meals.transitions(n.h.MEAL, "cpu")
        self.assertEqual(transitions.shape, (144, 3))
        for energy in range(1, 13):
            for integrity in range(1, 13):
                for command in range(3):
                    e = min(12, energy - 2 + 5 * (command != 0))
                    h = min(12, integrity + 1 - 5 * (command == 2))
                    expected = (e - 1) * 12 + h - 1 if e > 0 and h > 0 else -1
                    self.assertEqual(
                        int(transitions[(energy - 1) * 12 + integrity - 1, command]),
                        expected,
                    )


class Reachable(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = n.h.create("latent", 188001)
        cls.data = n.run(cls.model, "latent", SMALL)

    def test_actual_reserves_at_each_controlled_decision(self):
        measured = []
        original = self.model.step

        def watch(obs, *a, **kw):
            measured.append(obs["internal"].clone())
            return original(obs, *a, **kw)

        with patch.object(self.model, "step", side_effect=watch):
            n.probe(self.model, "latent", SMALL)
        for sign in (0, 1):
            base = sign * 36
            for j, (e, h) in enumerate(n.END.values()):
                x, y = e + 1, h - 3 + 5 * sign
                for t in range(3):
                    inputs = measured[base + 3 * j + t]
                    want = inputs.new_tensor([x, y]) / 12
                    torch.testing.assert_close(inputs, want.expand_as(inputs))
                    x = x - 2 + 5 * (t == 0)
                    y = y + 1 - 5 * sign * (t == 0)
                for k in range(3):
                    inputs = measured[base + 12 + 4 * k + j]
                    want = inputs.new_tensor([e, h] if k != 2 else [8, 8]) / 12
                    torch.testing.assert_close(inputs, want.expand_as(inputs))

    def test_hidden_readings_and_exactly_shared_references(self):
        p = n.probe(self.model, "unfelt", SMALL)
        stats = n.check_probe(p, "unfelt", SMALL)
        self.assertFalse(stats[n.PRIMARY].any())
        p["harmful.familiar.history"][1][0][0] = 0.85
        with self.assertRaises(ValueError):
            n.check_probe(p, "unfelt", SMALL)
        p = deepcopy(self.data["probes"])
        p["harmful.familiar.history"][-1][0][0] = 0.85
        with self.assertRaises(ValueError):
            n.check_probe(p, "latent", SMALL)

    def test_audit_rebuilds_all_current_events(self):
        first = n.inspect(self.data, "latent", SMALL)
        self.assertEqual(first["lifetime"] + first["lost"], first["ceiling"])
        changed = deepcopy(self.data)
        changed["batches"][0]["counts"]["ceiling"] += 1
        with self.assertRaises(ValueError):
            n.inspect(changed, "latent", SMALL)
        changed = deepcopy(self.data)
        changed["batches"][0]["actions"][0][0] = 3
        with self.assertRaises(ValueError):
            n.inspect(changed, "latent", SMALL)

    def test_missing_cases_do_not_become_zeros(self):
        row = n.inspect(self.data, "latent", SMALL)
        rows = {(s, m): dict(row) for s in n.SEEDS for m in n.MODES}
        key = "hungry.tried.viable"
        for r in rows.values():
            r[key] = torch.ones(1)
        rows[n.SEEDS[0], "latent"][key] = None
        rows[n.SEEDS[1], "grounded"][key] = None
        summary = n.summarize(rows, repeats=12)
        self.assertEqual(summary["units"], 7)
        self.assertEqual(summary["estimates"]["latent." + key]["mean"], [1.0])
        self.assertIn("grounded." + key, summary["missing"])
        self.assertNotIn("grounded." + key, summary["estimates"])

    def test_reproduction_checks_sources_and_outcomes(self):
        with (
            TemporaryDirectory() as path,
            patch.object(n.h, "read", return_value=self.model),
        ):
            root = Path(path)
            f = root / "latent-187101.json.gz"
            n.save(f, {"source": "test"})
            options = {
                "root": root,
                "out": root / "result",
                "design": SMALL,
                "seeds": [187101],
                "modes": ["latent"],
            }
            n.study(**options)
            n.study(**options, audit=True)
            n.study(**options, reproduce=True)
            with self.assertRaises(ValueError):
                n.study(**{**options, "design": replace(SMALL, seed=4)}, audit=True)
            n.save(f, {"changed": True})
            with self.assertRaises(ValueError):
                n.study(**options, audit=True)
