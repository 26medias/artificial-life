import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import torch

from alife.analysis.extraction import pack, replay, unpack
from alife.experiments import evaluate_grazing as evaluate
from alife.experiments import grazing
from alife.experiments.archive import load, save
from alife.experiments.collective import Search
from alife.spatial.cover import Cover


class ExtractionTests(unittest.TestCase):
    def test_independent_openings_and_persistent_visits(self):
        path = torch.tensor([[[0, 1]], [[1, 0]], [[0, 1]]])
        layer = Cover(wear=0.2, closure=0.0, refill=0.0, rate=0.25)
        common = replay(layer, 2, path)
        own = replay(layer, 2, path, private=True)
        expected = common.new_tensor([[0.05, 0.10, 0.15], [0.05, 0.05, 0.10]])
        torch.testing.assert_close(
            torch.stack([common[:, 0, 0], own[:, 0, 0]]), expected
        )
        torch.testing.assert_close(common[:, :, 0], common[:, :, 1])
        solo = path[:, :, :1]
        torch.testing.assert_close(
            replay(layer, 2, solo), replay(layer, 2, solo, private=True)
        )

    def test_proportional_split_after_pressure_differs(self):
        layer = Cover(wear=0.5, closure=0.0, refill=0.0, rate=1.0)
        path = torch.tensor([[[0, 1]], [[0, 0]], [[0, 0]]])
        own = replay(layer, 2, path, private=True)
        torch.testing.assert_close(
            own[:, 0], own.new_tensor([[0.5, 0.5], [1 / 3, 1 / 6], [0.0, 0.0]])
        )
        torch.testing.assert_close(
            own.flip(2), replay(layer, 2, path.flip(2), private=True)
        )
        shared = replay(layer, 2, path)
        torch.testing.assert_close(shared[1, 0], shared.new_tensor([0.25, 0.25]))

    def test_periodic_and_large_cell_changes_round_trip(self):
        path = torch.tensor(
            [[[65535, 31], [0, 1900]], [[0, 31], [8, 1980]], [[1, 31], [45, 8]]]
        )
        data = pack(path, 65536)
        self.assertTrue(torch.equal(path, unpack(data, 3, 2, 2, 65536)))
        with self.assertRaises(ValueError):
            unpack(data, 3, 2, 2, 65535)
        with self.assertRaises(ValueError):
            unpack(data, 3, 2, 4, 65536)
        with self.assertRaises(ValueError):
            replay(Cover(), 10, path)
        with self.assertRaises(ValueError):
            pack(-path, 65536)

    def compare(self, device):
        cfg = replace(evaluate.BASE, worlds=8, steps=54, start=27, horizon=67)
        weights = {"survival": torch.randn(50) * 0.55, "bare": torch.randn(50) * 0.55}
        for case in ("survival", "bare", "masked"):
            data = evaluate.evaluate(cfg, case, weights, device)
            result = evaluate.analyze(cfg, case, data)
            self.assertEqual(result["first_mismatch"], 0.0)
            if case == "bare":
                self.assertAlmostEqual(result["private"], result["intake"], places=6)
            self.assertLessEqual(result["early"], result["alive"])
            data["intake"][2][1] *= 0.7
            with self.assertRaises(ValueError):
                evaluate.analyze(cfg, case, data)

    def test_paths_explain_intake_and_first_removal(self):
        self.compare("cpu")

    def test_first_loss_is_checked_even_if_intake_matches(self):
        cfg = replace(evaluate.BASE, worlds=2, steps=5, window=3, start=2, horizon=6)
        data = evaluate.evaluate(cfg, "survival", {"survival": torch.zeros(50)}, "cpu")
        data["time"][0][0] = 0
        with self.assertRaisesRegex(ValueError, "Earliest death"):
            evaluate.analyze(cfg, "survival", data)

    def test_replay_near_zero_uses_the_original_precision(self):
        sample = Path("results/grazing/evaluation/149113/survival.json.gz")
        raw = load(sample)["data"]
        cfg = evaluate.BASE
        row = 205
        columns = raw["path"][row * 14 : (row + 1) * 14]
        path = unpack(columns, cfg.steps, 1, 14, 400)
        expected = min(raw["time"][row])
        self.assertEqual(expected, 130)
        for dtype, delta in [(torch.float32, 0), (torch.float64, -1)]:
            received = replay(grazing.LAYER, 400, path, dtype=dtype)
            self.assertEqual(evaluate.first_loss(received).item(), expected + delta)

    def test_cuda_histories_survive_cpu_reconstruction(self):
        if not torch.cuda.is_available():
            self.skipTest("CUDA only")
        self.compare("cuda")

    def test_matched_world_archive(self):
        cfg = replace(evaluate.BASE, worlds=3, steps=5, window=3, start=2, horizon=6)
        search = Search(generations=2, steps=3, candidates=5, replicates=2, elite=2)
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / "trained"
            out = Path(temp) / "measured"
            grazing.study(root, "cpu", seeds=[90], cfg=search)

            def run(**kw):
                return evaluate.study(
                    root, out, "cpu", seeds=[90], cfg=cfg, search=search, **kw
                )

            report = run()
            self.assertEqual(report, run(audit=True))
            self.assertEqual(set(report["means"]), set(evaluate.CASES))
            path = out / "90/vision.json.gz"
            data = load(path)
            data["settings"]["contact"] = True
            save(path, data)
            with self.assertRaises(ValueError):
                run(audit=True)
