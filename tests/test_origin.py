import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import torch

from alife.core import Layout
from alife.experiments.origin import (
    Design,
    decode,
    encode,
    evolve,
    export,
    founders,
    read,
)
from alife.habitats.signaling import GROUP, build
from alife.learning.signaling import ClearingCourse, Schedule
from alife.neural.heredity import CircuitSpec, InheritedCell, affine


class OriginTests(unittest.TestCase):
    def setUp(self):
        self.design = Design(worlds=4, population=24, generations=11, interval=5)

    def test_supports_non_chemical_features_and_private_state(self):
        spec = CircuitSpec(1, 1, 2, retention=0.25)
        cell = InheritedCell(spec)
        self.assertEqual(spec.loci, 7)
        layout = Layout(1, 2, torch.device("cpu"))
        values = torch.tensor([[[1.0], [-1.0]]])
        genes = {
            "afferent": torch.tensor([[[[1.0, 0.0, 0.0]], [[1.0, 0.0, 0.0]]]]),
            "efferent": torch.tensor(
                [[[[1.0, 0.0], [-1.0, 0.0]], [[1.0, 0.0], [-1.0, 0.0]]]]
            ),
        }
        out, new = cell(values, cell.initial(layout), genes)
        expected = values.tanh() * 0.75
        torch.testing.assert_close(new["activity"], expected)
        torch.testing.assert_close(out, torch.cat([expected, -expected], -1))
        self.assertFalse(cell.initial(layout)["activity"].any())
        self.assertEqual(sum(p.numel() for p in cell.parameters()), 0)
        with self.assertRaises(ValueError):
            affine(values, genes["afferent"])

    def test_engine_and_batch_share_the_genomic_trait(self):
        cfg, brain, genome = self.design.setup("siblings")
        self.assertEqual(brain.spec.loci, 163)
        engine = build(cfg, brain, genome=genome, debug=True)
        state = engine.start(worlds=32, seed=1483)
        genes = state.groups[GROUP].genes
        setup = Schedule(**{k: state.fields[k] for k in ("first", "offers", "effect")})
        trip = ClearingCourse(cfg, "cpu").run(
            brain, setup, None, inherited=genes, diagnostics=True
        )
        for t in range(cfg.steps):
            step = engine(state)
            frame = step.records[GROUP]
            torch.testing.assert_close(
                frame.actions, {k: v[t] for k, v in trip.decisions.items()}
            )
            torch.testing.assert_close(
                frame.signals, {k: v[t] for k, v in trip.signals.items()}
            )
            torch.testing.assert_close(
                frame.events, {k: v[t] for k, v in trip.events.items()}
            )
            state = step.state
        torch.testing.assert_close(state.groups[GROUP].memory, trip.state)
        torch.testing.assert_close(state.groups[GROUP].genes, genes)
        quiet = ClearingCourse(cfg, "cpu").run(
            brain,
            setup,
            None,
            inherited=genes,
            diagnostics=True,
            sense_own=False,
            isolated=True,
        )
        self.assertFalse(quiet.measurements["scent"].any())

    def test_persistence_and_standing_variation(self):
        initial = founders(self.design, "mixed", 111)
        end, report = evolve(self.design, "standing", 111)
        torch.testing.assert_close(initial, founders(self.design, "standing", 111))
        labels = torch.tensor(report["families"])
        self.assertTrue((labels[:, ::2] == labels[:, 1::2]).all())
        for key, value in end.items():
            torch.testing.assert_close(
                value,
                initial[key][torch.arange(len(labels))[:, None], labels],
                rtol=0,
                atol=0,
            )
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "test.json.gz"
            export(path, end, report)
            recovered, info = read(path)
            self.assertEqual(report, info)
            torch.testing.assert_close(end, recovered, rtol=0, atol=0)
        self.assertEqual([row["count"] for row in report["history"]], [5, 5, 1])

    def test_reproducible_sibling_variation(self):
        a, ma = evolve(self.design, "siblings", 229)
        b, mb = evolve(self.design, "siblings", 229)
        torch.testing.assert_close(a, b, rtol=0, atol=0)
        self.assertEqual(ma, mb)
        self.assertTrue((a["afferent"][:, ::2] != a["afferent"][:, 1::2]).any())
        self.assertTrue(all(min(z["same_parent"]) == 1 for z in ma["history"]))
        self.assertTrue(
            (
                torch.tensor(ma["families"])[:, ::2]
                == torch.tensor(ma["families"])[:, 1::2]
            ).all()
        )
        bad = encode(a)
        bad["afferent"]["indices"][0] = -1
        with self.assertRaises(ValueError):
            decode(bad)
        with self.assertRaises(ValueError):
            replace(self.design, population=13)
