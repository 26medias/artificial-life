"""No observer-only identification information enters the private sensory link."""

import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import torch

from alife.experiments import rewiring as r
from alife.experiments.archive import load, save


class RewiringTests(unittest.TestCase):
    def setUp(self):
        self.design = r.Design(16, 8, 122, (0, 2, 4))
        self.layout = r.Layout(8, 1, torch.device("cpu"))
        self.first = r.wiring(self.layout, 9, 97, 1, 0)
        self.second = r.wiring(self.layout, 9, 97, 1, 1)
        self.link = r.Pairing(9, 6)
        self.views = [
            r.sense(r.SCENE, r.environment(r.SCENE, 8, 97, j)) for j in (0, 1)
        ]

    def test_permuting_receptors_precedes_pairing(self):
        x = self.views[0]["odor"]
        after = r.chemical(x, self.first)
        before = x.gather(-1, self.first[:, None, None, :].expand_as(x))
        unmodified = torch.arange(9).expand(8, 9)
        torch.testing.assert_close(after, r.chemical(before, unmodified))
        torch.testing.assert_close(after.sum(-1), torch.zeros(8), atol=2e-6, rtol=0)
        self.assertFalse(r.chemical(torch.zeros_like(x), self.first).any())
        for order in (self.first, self.second):
            self.assertTrue(torch.equal(order.sort(-1).values, unmodified))

    def test_simultaneous_signal_or_temporal_mismatch(self):
        w = self.link.initial(self.layout)
        a, b = self.views
        for swapped in (False, True):
            projected = r.pair_step(self.link, w, self.views, self.first, swap=swapped)
            expected = w
            for i, j in zip((a, b), (b, a) if swapped else (a, b), strict=True):
                x = r.visual(i["light"])[:, None]
                y = r.chemical(j["odor"], self.first)[:, None]
                expected = self.link.observe(expected, y, x)
            torch.testing.assert_close(projected, expected, rtol=0, atol=0)
        self.assertFalse(w.any())

    def test_transplant_row_correction_is_equivariant(self):
        w = self.link.initial(self.layout)
        p = r.pair_step(self.link, w, self.views, self.first)
        q = r.pair_step(self.link, w, self.views, self.second)
        corrected = r.transplant(p, self.first, self.second)
        torch.testing.assert_close(q, corrected)
        x = r.sense(r.SCENE, r.environment(r.SCENE, 8, 97, 3))["odor"]
        test1 = self.link(p, r.chemical(x, self.first)[:, None])
        test2 = self.link(corrected, r.chemical(x, self.second)[:, None])
        torch.testing.assert_close(test1, test2, rtol=1e-4, atol=3e-6)
        self.assertFalse(torch.equal(q, p))

    def test_order_change_keeps_prior_state_and_contacts_have_no_role(self):
        snapshots = r.practice(
            self.design,
            1,
            r.SCENE,
            self.layout,
            [self.first, self.second],
            {"normal": self.link},
        )
        before = snapshots["normal", "paired", 4]
        self.assertGreater(before.count_nonzero(), 0)
        for arm in ("stable", "changed"):
            self.assertTrue(torch.equal(before, snapshots["normal", arm, 0]))
        self.assertFalse(
            torch.equal(
                snapshots["normal", "changed", 4], snapshots["normal", "stable", 4]
            )
        )
        self.assertFalse(snapshots["normal", "paired", 0].any())

    def test_reconstruct_all_estimates_and_reject_modified_batches(self):
        for kw in (
            {"batch": 1},
            {"times": (0, 1, 4)},
            {"times": (0, 2, 2)},
            {"worlds": 15},
        ):
            with self.assertRaises(ValueError):
                replace(self.design, **kw)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)

            def run(**kwargs):
                return r.study(root, design=self.design, repeats=32, **kwargs)

            report = run()
            self.assertEqual(report, run(audit=True))
            self.assertEqual(report, run(reproduce=True))
            path = root / "batches.json.gz"
            raw = load(path)
            # Keep the summary internally possible, but break branch identity.
            raw["observations"][0]["slow.stable"][0][0] = 0.875
            save(path, raw)
            with self.assertRaisesRegex(ValueError, "unchanged branch"):
                run(audit=True)
            with self.assertRaisesRegex(ValueError, "Replay changed"):
                run(reproduce=True)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_cuda_assay_invariants(self):
        rows = [r.histories(self.design, i, device="cuda") for i in (0, 1)]
        result = r.estimates(rows, self.design, repeats=16)
        self.assertEqual(result["units"], 2)
        self.assertEqual(result["estimates"]["slow.paired.correct"]["mean"][0], 0.5)
