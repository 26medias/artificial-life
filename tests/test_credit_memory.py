import unittest
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from alife.experiments import credit_memory as m
from alife.experiments import train_credit as train


class ReplayTests(unittest.TestCase):
    def test_addresses_have_no_unavailable_inputs(self):
        local = torch.zeros(8, 4, 7)
        local[4:, 2, 6] = 1
        use = torch.tensor([0.0, 0.0, 1.0, 1.0] * 2)
        change = torch.tensor([0.0, 1.0, -1.0, 1.0] * 2)
        code = m.address(local, use, change)
        torch.testing.assert_close(code, torch.arange(8))
        model = m.SmallRule(torch.arange(8) / 7)
        gain, _, _ = model.regulate(
            local,
            None,
            change,
            {
                "used": torch.stack((1 - use, use), -1),
                "phase": 0,
                "pool": 0,
                "drive": 0,
                "history": 0,
            },
            training=False,
            block=None,
        )
        torch.testing.assert_close(gain[..., 1], 3 * code / 7)
        alternative = m.alternatives(torch.full((8,), 0.5))
        self.assertEqual(alternative["touch"].sum(), 4)
        self.assertEqual(alternative["active"].sum(), 2)
        self.assertEqual(alternative["majority"].sum(), 0)

    def test_empty_cells_use_the_overall_mean_and_birth_is_excluded(self):
        local = torch.zeros(4, 2, 1, 3, 7)
        context = torch.zeros(4, 2, 1, 6)
        p = torch.zeros(4, 2, 1)
        p[0] = 1
        p[1] = 0.6
        log = m.Log(local, context, None, None, p)
        count, table = m.estimate(log)
        self.assertEqual(count.tolist(), [6, 0, 0, 0, 0, 0, 0, 0])
        torch.testing.assert_close(table, torch.full((8,), 0.2))

    def test_recurrent_probe_and_held_out_imitation(self):
        cfg = m.Study(worlds=4, steps=20)
        fit = train.Fit(worlds=4, steps=6, batches=2)
        with TemporaryDirectory() as folder:
            root = Path(folder)
            train.study(root, "cpu", seeds=(17,), fit=fit)
            args = {"cfg": cfg, "fit": fit, "seeds": (17,)}
            first = m.study(root, root / "memory", "cpu", **args)
            second = m.study(root, root / "memory", "cpu", **args, audit=True)
            self.assertEqual(first, second)
            a = first["mechanism"]["leaky"]
            self.assertLess(a["restore_max"], 3e-6)
            self.assertAlmostEqual(a["channels"]["all"][0], a["lag"]["0"][0], places=5)
            self.assertEqual(len(first["trials"]["home"]["all"]["means"]), 6)
            source = m.load(root / "memory" / "leaky-17.json.gz")["data"]
            for key in ("count", "lag", "error", "net"):
                data = deepcopy(source)
                if key == "count":
                    data["counts"][6] += 1
                if key == "lag":
                    data["lag"]["0"] += 0.1
                if key == "error":
                    data["error"] = 0.1
                if key == "net":
                    data["trials"]["inertia"]["net"]["touch"]["all"].pop()
                with self.assertRaises(ValueError):
                    m.verify(data, cfg, "leaky")
