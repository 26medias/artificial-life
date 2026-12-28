import unittest
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch

from alife.analysis.estimates import paired_blocks, paired_curves
from alife.experiments import offspring as o
from alife.habitats.brood import Brood


class Summaries(unittest.TestCase):
    def test_whole_blocks_and_missing_donors(self):
        ids = (81, 44, 91, 3)
        fits = {i: {"always": [i, -i], "missing": [0], "later": [i]} for i in ids}
        fits[81]["later"] = None
        fits[44]["missing"] = None
        result = paired_blocks(fits, ids, seed=1, development=1, repeats=64, chunk=1)
        self.assertEqual(result["seeds"], list(ids))
        self.assertEqual(result["development"], [81])
        self.assertEqual(result["fits"]["missing"], [[0], None, [0], [0]])
        target = paired_curves(
            {k: [fits[i][k] for i in ids[1:]] for k in ("always", "later")},
            seed=1,
            repeats=64,
        )
        self.assertEqual(result["estimates"], target["estimates"])
        for bad in ((44, 81, 3), (81, 44, 3, 3, 91)):
            with self.assertRaises(ValueError):
                paired_blocks(fits, bad, seed=1, development=1)
        fits[44]["always"] = [1]
        with self.assertRaises(ValueError):
            paired_blocks(fits, ids, seed=1, development=1)

    def test_give_each_occupied_population_an_equal_vote(self):
        masks = {
            "active": torch.tensor([[1, 1], [1, 0], [0, 0]], dtype=torch.bool),
            "silent": torch.tensor([[0, 0], [1, 1], [1, 0]], dtype=torch.bool),
        }
        rates = o.assignments({k: torch.ones(3, 2, 2) for k in masks})
        data = {k: torch.zeros(3, 2, len(o.COLUMNS), dtype=torch.double) for k in rates}
        data["active.inherited"][..., 0] = torch.tensor([[1, 3], [10, 100], [80, 80]])
        data["silent.inherited"][..., 0] = torch.tensor([[20, 20], [1, 3], [5, 10]])
        values = o.compare(data, masks, rates)
        self.assertEqual(values["active.worlds"], 2)
        self.assertEqual(values["active.donors"], 3)
        self.assertEqual(values["active.inherited-zero.lifetime"], 6)
        self.assertEqual(values["matched.worlds"], 1)
        self.assertEqual(values["matched.active-silent.lifetime"], 8)
        masks["active"].zero_()
        empty = o.compare(data, masks, rates)
        self.assertIsNone(empty["active.inherited.lifetime"])
        self.assertIsNone(empty["matched.active-silent.lifetime"])
        self.assertEqual(empty["silent.inherited.lifetime"], 3.5)
        data["unit"][0, 0, -1] = 1
        with self.assertRaises(ValueError):
            o.compare(data, masks, rates)


class NewLives(unittest.TestCase):
    def setUp(self):
        self.model = o.b.h.create("immediate", 194001)
        self.design = o.b.Design(6, 194001, (6, 16))
        self.rate = torch.tensor([[0.0, 1.0, -0.25, 0.6]]).expand(6, 4)

    def life(self, body="anchor", device="cpu", capture=0):
        return o.follow(
            self.model,
            o.BODIES[body],
            self.rate,
            self.design.first,
            self.design,
            block=8,
            device=device,
            capture=capture,
        )

    def test_survival_census_inside_block_and_damaged_records(self):
        row = self.life()
        body = o.BODIES["anchor"]
        saved = o.pack(row)
        self.assertTrue(
            torch.equal(o.inspect(saved, self.rate, body, self.design), row)
        )
        self.assertTrue(row[:, 0, o.COLUMNS.index("adapted")].eq(0).all())
        self.assertTrue(row[:, 1:, o.COLUMNS.index("adapted")].gt(0).any())
        # Read the census inside a block without changing its draw schedule.
        shifted = o.follow(
            self.model,
            body,
            self.rate,
            self.design.first,
            replace(self.design, ticks=(8, 16)),
            block=8,
        )
        keep = [i for i, k in enumerate(o.COLUMNS) if k != "early"]
        self.assertTrue(torch.equal(row[..., keep], shifted[..., keep]))
        self.assertTrue(torch.equal(shifted[..., 1].bool(), row[..., 0] >= 8))
        for name in o.COLUMNS:
            corrupt = deepcopy(saved)
            corrupt[name][0][0] = 10000.0
            with self.subTest(name=name), self.assertRaises(ValueError):
                o.inspect(corrupt, self.rate, body, self.design)

    def test_controls_and_mutation_must_keep_opening_choices(self):
        for name in ("anchor3", "stride", "flow"):
            row = self.life(name)
            flat = o.follow(
                self.model,
                o.BODIES[name],
                self.rate * 0,
                self.design.first,
                self.design,
                block=8,
            )
            self.assertTrue(torch.equal(row[..., -2:], flat[..., -2:]))
            self.assertTrue(torch.equal(row[:, 0], flat[:, 0]))

    def test_replay_requires_same_donors_and_source_weights(self):
        seed = o.p.SEEDS[-1]
        life = Brood(founders=4, slots=6, mature=1, threshold=8, youngest=10, oldest=20)
        source = replace(self.design, ticks=(8,))
        with (
            TemporaryDirectory() as d,
            patch.object(o.b.h, "read", return_value=self.model),
        ):
            root = Path(d)
            o.save(root / f"immediate-{seed}.json.gz", {"weights": 1})
            base = {"extra": root, "block": 8, "life": life, "seeds": [seed]}
            o.p.study(root / "population", design=source, arms=o.p.ARMS[:2], **base)
            args = {
                "populations": root / "population",
                "source": source,
                "design": self.design,
                "arms": ["immediate.anchor"],
                **base,
            }
            out = root / "test"
            result = o.study(out, **args)
            self.assertIn(o.PRIMARY, result[seed])
            o.study(out, **args, audit=True)
            o.study(out, **args, reproduce=True)
            archive = out / f"immediate.anchor-{seed}.json.gz"
            data = o.load(archive)
            data["lives"]["zero"]["early"][0][0] = 4
            o.save(archive, data)
            with self.assertRaises(ValueError):
                o.study(out, **args, audit=True)
            path = root / "population" / f"immediate.anchor.silent-{seed}.json.gz"
            envelope = o.load(path)
            envelope["torch"] = "changed"
            o.save(path, envelope)
            with self.assertRaisesRegex(ValueError, "Wrong source"):
                o.study(out, **args, audit=True)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA lifetime")
    def test_capture(self):
        self.assertTrue(
            torch.equal(self.life("anchor3", "cuda"), self.life("anchor3", "cuda", 4))
        )
