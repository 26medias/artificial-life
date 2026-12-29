import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch

from alife.experiments import label_check as check
from tests.test_newborn import DESIGN, model


class ArbitraryLabels(unittest.TestCase):
    def test_world_level_randomization(self):
        values = torch.tensor([[[0.8, 0.8, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]]])
        label = torch.tensor([[[True, True, False, False]] * 2])
        result = check.randomization(values, label, repeats=4096)
        self.assertAlmostEqual(result["observed"], 0.4)
        self.assertAlmostEqual(result["two_sided"], 1 / 3, delta=0.03)
        self.assertEqual(
            check.randomization(values, ~label, repeats=4096)["two_sided"],
            result["two_sided"],
        )
        self.assertEqual(
            check.randomization(values * 0, label, repeats=40)["two_sided"], 1
        )
        with self.assertRaises(ValueError):
            check.randomization(values, label | ~label)

    def test_same_events_with_reversed_labels_and_distinct_new_seeds(self):
        p = check.d.SEEDS[0]
        with (
            TemporaryDirectory() as temp,
            patch.object(check.d.n.r, "read", return_value=model()),
        ):
            path = Path(temp)
            (path / f"history-{p - 38000}.json.gz").write_bytes(b"eye")
            (path / f"buffered-{p}.json.gz").write_bytes(b"motion")
            args = {"policies": path, "root": path, "design": DESIGN}
            folder = path / "populations"
            check.d.study(out=folder, seeds=[p], **args)
            check.e.study(
                out=path / "evaluation",
                populations=folder,
                seeds=[p],
                repeats=1,
                **args,
            )
            check.reverse(p, path, **args)
            with self.assertRaises(ValueError):
                check.d.study(
                    out=folder, seeds=[p], **args, audit=True, seed_offset=check.OFFSET
                )
            with self.assertRaises(ValueError):
                check.e.study(
                    out=path / "evaluation",
                    populations=folder,
                    seeds=[p],
                    repeats=1,
                    **args,
                    audit=True,
                    seed_offset=check.OFFSET,
                )
