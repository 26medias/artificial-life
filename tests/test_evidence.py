import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import torch

from alife.core import Layout
from alife.experiments import evidence as e
from alife.experiments.archive import load
from alife.neural.evidence import Evidence, PredictiveMemory


class PrivateForecasts(unittest.TestCase):
    def compare(self, device, *, fixed=False, stores=3, steps=9, heads=2):
        layout = Layout(3, 4, torch.device(device), torch.float64)
        spec = Evidence(channels=5, outcomes=3, heads=heads, width=7, count=stores)
        model = PredictiveMemory(spec).to(device=device, dtype=layout.dtype)
        x = torch.randn(3, 4, steps, 5, dtype=layout.dtype, device=device)
        y = x + 0.06 * torch.randn_like(x)
        z = torch.randint(1, 3, (3, 4, steps, 3), device=device)
        estimates, confidence, weights = model.predict_sequence(x, y, z, fixed=fixed)
        memory = model.initial(layout)
        for t in range(steps):
            before = {k: v.clone() for k, v in memory.items()}
            pred, strength = model(x[:, :, t : t + 1], memory, fixed=fixed)
            torch.testing.assert_close(pred.squeeze(2), estimates[:, :, t])
            torch.testing.assert_close(strength.squeeze(2), confidence[:, :, t])
            if not fixed:
                torch.testing.assert_close(
                    memory["scores"].softmax(-1), weights[:, :, t]
                )
            memory2 = model.write(memory, y[:, :, t], z[:, :, t], layout.founders())
            for k in memory:
                torch.testing.assert_close(memory[k], before[k])
            memory = memory2
            self.assertTrue(memory["valid"].sum(-1).eq(min(stores, t + 1)).all())
        estimates[..., 0].sum().backward()
        self.assertTrue(all(p.grad.isfinite().all() for p in model.parameters()))

    def test_batched_forecasts_equal_private_online_forecasts(self):
        self.compare("cpu")
        self.compare("cpu", fixed=True)
        self.compare("cpu", stores=1, steps=1, heads=1)
        self.compare("cpu", stores=1, steps=7, heads=1)

    @unittest.skipUnless(torch.cuda.is_available(), "Requires CUDA")
    def test_online_forecasts_on_cuda(self):
        self.compare("cuda")

    def test_no_current_outcome_or_future_reaches_forecast(self):
        x, y, z = e.sequence(331, 0, e.TASK, 19, 12)
        model = e.create(331, "adaptive")
        first = model.predict_sequence(x, y, z)
        y[:, 4:] *= -1
        z[:, 4:] = z[:, 4:].flip(-1)
        x[:, 5:] *= -3
        for u, v in zip(first, model.predict_sequence(x, y, z), strict=True):
            torch.testing.assert_close(u[:, :5], v[:, :5])
        self.assertTrue(first[0][:, 0].eq(0.5).all())
        self.assertTrue(first[1][:, 0].eq(0).all())
        self.assertTrue(first[2][:, :2].eq(0.25).all())

    def test_inactive_and_absent_contacts_do_not_update(self):
        layout = Layout(2, 2, torch.device("cpu"))
        model = e.create(337, "adaptive")
        x = torch.randn(2, 2, 8)
        mask = torch.tensor([[False, True], [True, True]])
        value = torch.tensor([[[1, 0], [0, 0]], [[0, 1], [2, 1]]])
        state = model.write(model.initial(layout), x, value, mask)
        self.assertEqual(state["valid"].sum(-1).tolist(), [[0, 0], [1, 1]])
        torch.testing.assert_close(
            state["values"][1, 1, 0], torch.tensor([2 / 3, 1 / 3])
        )
        pred, support = model(x.unsqueeze(-2), state)
        self.assertTrue(pred[0].eq(0.5).all())
        self.assertTrue(support[0].eq(0).all())
        self.assertGreater(pred[1, 0, 0, 1], 0.9)
        self.assertEqual(state["scores"].abs().sum().item(), 0)
        unchanged = model.write(state, x, value, torch.zeros_like(mask))
        for k in state:
            torch.testing.assert_close(state[k], unchanged[k])
        with self.assertRaises(ValueError):
            model.write(state, x, value, mask[0])
        with self.assertRaises(ValueError):
            model.predict_sequence(x, x, value)

    def test_same_population_of_projections_and_paired_fits(self):
        for mode in e.MODES:
            m = e.create(71, mode)
            torch.testing.assert_close(
                m.project.weight, e.create(71, "adaptive").project.weight
            )
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            fit = e.Fit(worlds=7, batches=2, steps=5)
            e.study(root, seeds=(71,), fit=fit)
            e.study(root, seeds=(71,), fit=fit, audit=True)
            for mode in e.MODES:
                model = e.read(root, mode, 71, fit)
                self.assertEqual(model.spec, e.spec(mode))
            data = load(root / "fixed-71.json.gz")
            with self.assertRaises(ValueError):
                e.validate(data, "adaptive", 71, fit)
            with self.assertRaises(ValueError):
                e.validate(data, "fixed", 71, replace(fit, steps=6))
            with self.assertRaises(ValueError):
                Evidence(5, precision=float("inf"))


class ForecastAssay(unittest.TestCase):
    def test_distinguishing_histories_see_the_same_objects(self):
        from alife.experiments import evaluate_evidence as ev

        for flip in (False, True):
            probe = ev.Ordered(17, "cpu", "shuffled", flip, receptor=e.TASK)
            for sign in ev.c.SIGNS:
                seen = []
                observed = []
                for t in range(6):
                    material, speed, gain = probe.event(t, sign)
                    a, b = gain.chunk(2)
                    torch.testing.assert_close(a, b)
                    seen.append(torch.cat([material, speed], -1))
                    observed.append(gain)
                x, y = torch.cat(seen, 1).chunk(2)
                match = (x[:, :, None] == y[:, None, :]).all(-1)
                self.assertTrue(match.sum(-1).eq(1).all())
                self.assertTrue(match.sum(-2).eq(1).all())
                self.assertTrue((x != y).any(-1).sum(-1).eq(2).all())
                cues, expected = ev.questions(probe, sign)
                self.assertTrue(torch.equal(*cues.chunk(2)))
                for i, cue in enumerate(ev.c.TESTS):
                    self.assertEqual(expected[0, i] == expected[1, i], cue.familiar)
                    material = probe.bank[:, "AB".index(cue.material)]
                    speed = probe.speeds[cue.speed][:, 0, 0]
                    a, b = torch.cat(observed, 1).chunk(2)
                    relevant = [
                        a[(x[:, :, :6] == material[:17, None]).all(-1)],
                        b[y[:, :, 6] == speed[:, None]],
                    ]
                    for law, rows in enumerate(relevant):
                        self.assertTrue(rows.eq(expected[law, i]).all())

    def test_exchanging_only_the_scores_preserves_records(self):
        from alife.experiments import evaluate_evidence as ev

        model = e.create(125, "adaptive")
        probe = ev.Ordered(13, "cpu", "original", False, receptor=e.TASK)
        state = ev.acquire(probe, model, "positive")
        swapped = ev.swap_scores(state)
        torch.testing.assert_close(swapped["scores"][:13], state["scores"][13:])
        for key in ("values", "valid", "codes"):
            self.assertIs(state[key], swapped[key])
        for k, v in ev.swap_scores(swapped).items():
            torch.testing.assert_close(v, state[k])
        self.assertTrue(state["valid"].sum(-1).eq(6).all())

    def test_audit_reruns_the_forecasts_and_detects_edits(self):
        from alife.experiments import evaluate_evidence as ev
        from alife.experiments.archive import save

        with tempfile.TemporaryDirectory() as folder:
            root, out = Path(folder) / "fit", Path(folder) / "results"
            fit = e.Fit(batches=1, worlds=8, steps=3)
            assay = ev.Assay(paired=6, stream=7, change=4)
            seeds = (37, 53)
            e.study(root, fit=fit, seeds=seeds)
            report = ev.study(root, out, fit=fit, assay=assay, seeds=seeds)
            for name in ev.LAWS:
                key = name + ".stable.assigned.adaptive"
                values = report["means"][key]
                reverse = report["means"][key.replace("stable", "reversed")]
                self.assertAlmostEqual(values[0], 0.5)
                self.assertEqual(values[:4], reverse[:4])
                self.assertAlmostEqual(values[4] + reverse[4], 1.0, places=6)
            ev.study(root, out, fit=fit, assay=assay, seeds=seeds, audit=True)
            path = out / "fixed-37.json.gz"
            data = load(path)
            data["histories"]["shuffled"][0]["forecasts"]["intact"]["motion"][
                "crossed"
            ] = 1.1
            save(path, data)
            with self.assertRaises(ValueError):
                ev.study(root, out, fit=fit, assay=assay, seeds=seeds, audit=True)
