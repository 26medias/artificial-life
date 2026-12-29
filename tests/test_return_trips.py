"""Two neural clocks, complementary worlds, reusable weights and checks on causal timing."""

import base64
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from alife.core import RandomStream
from alife.experiments import detours as d
from alife.experiments import evaluate_return_trips as e
from alife.experiments import return_trips as tr
from alife.experiments.archive import load
from alife.habitats import detour as h
from alife.neural import feedback
from examples.return_trips import experiment
from tools import return_trips_report as report
from tools.export_return_trips import OUT, export


def circuit(seed=360101, kind="changing"):
    return torch.tensor(
        load(tr.path(tr.ROOT, seed, kind))["weights"], dtype=torch.float64
    )


class Feedback(unittest.TestCase):
    def test_independent_of_organism_size_and_events(self):
        gen = torch.Generator().manual_seed(823)
        for n in (1, 2, 3, 7):
            state = torch.randn(6, n, generator=gen).double()
            x = torch.tensor([-1.0, 0.4, -0.5, 0.0, 1.0, 0.01]).double()
            w = torch.randn(n, 2 * n + 2, generator=gen).double()
            actual = feedback.update(state, x, w.flatten())
            expected = torch.tanh(
                state @ w[:, :n].T
                + w[:, n + 1]
                + x[:, None] * (state @ w[:, n + 2 :].T + w[:, n])
            )
            torch.testing.assert_close(actual, expected)
            routes = torch.randn(8, n, generator=gen).double()
            torch.testing.assert_close(
                feedback.readout(state, routes.flatten()), state @ routes.T
            )
            self.assertEqual(feedback.parameters(n), w.numel())
        for value in (0, 1.0, -1, True):
            with self.assertRaises(ValueError):
                feedback.parameters(value)

    def test_one_shared_brain_many_private_copies(self):
        self.assertEqual(tr.TOTAL, 85)
        genes = torch.stack([circuit(), circuit(361005)])
        prior = genes.clone()
        blank = torch.zeros((4, 2, 3), dtype=torch.float64)
        ate = torch.tensor([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=torch.bool)
        memory = tr.remember(genes, blank, ate)
        motor = tr.effective(genes, memory)
        self.assertFalse(blank.any())
        self.assertTrue(torch.equal(genes, prior))
        self.assertTrue(torch.equal(memory[0, 0], memory[1, 0]))
        self.assertFalse(torch.equal(memory[0, 1], memory[1, 1]))
        self.assertTrue(torch.equal(memory[2, 1], memory[0, 1]))
        for i in range(4):
            for j in range(2):
                offsets = genes[j, -12:].reshape(4, 3) @ memory[i, j]
                row = genes[j, :49].clone()
                row[10:44:11] += offsets
                torch.testing.assert_close(motor[i, j], row)
        motor.zero_()
        self.assertTrue(torch.equal(genes, prior))


class Trials(unittest.TestCase):
    def test_paired_local_evidence_no_starting_leak(self):
        n = 40
        for quantized in (True, False):
            base = tr.pair(n, 422, quantized=quantized)
            for k in ("air", "start", "meals"):
                self.assertTrue(torch.equal(base[k][:n], base[k][n:]))
            a, b = base["wood"].chunk(2)
            self.assertTrue(torch.equal(a[..., 0] + a[..., 2], b[..., 0] + b[..., 2]))
            self.assertTrue(torch.equal(a[..., 1::2], b[..., 1::2]))
            self.assertTrue(((a[:, 1, 2] - b[:, 1, 2]) == 3.5).all())
            obs = h.survey(
                *base["start"].unbind(-1),
                torch.zeros(2 * n),
                base["wood"],
                base["air"],
                h.DEFAULT,
                "intact",
            )
            self.assertTrue(torch.equal(obs[:n], obs[n:]))
            self.assertTrue(
                torch.equal(
                    tr.layout(base, torch.ones(n * 2, dtype=torch.bool))["wood"][:n], b
                )
            )

    def test_exchange_coupling_warmup_and_multiple_changes(self):
        cfg = tr.Design(groups=3, n=2, size=5, warm=2, rounds=6, probability=1)
        for i in range(4):
            a, x = tr.training(cfg, 830, i, "changing")
            b, y = tr.training(cfg, 830, i, "steady")
            self.assertTrue(all(torch.equal(v, b[k]) for k, v in a.items()))
            self.assertFalse(y.any())
            self.assertTrue(torch.equal(x[:, :2], x[:, 2:]))
            self.assertEqual(x[:, 0].tolist(), [False, i >= 2] * 3)
        self.assertEqual(
            e.changes(1, "three")[:, 0].int().tolist(),
            [0, 0, 1, 1, 1, 0, 0, 0, 1, 1, 1, 1],
        )
        self.assertTrue(torch.equal(e.changes(2, "once"), e.changes(2, "false_meal")))

    def test_real_pilot_and_reset_state(self):
        batch = tr.pair(*e.TEST)
        world = {k: v[[1, 257]] for k, v in batch.items()}
        weights = circuit()[None]
        # Make the narrower failed-feedback branch independently of the stored table.
        base = tr.series(world, weights, e.changes(1, "once")[:6], 120)
        alt = tr.series(world, weights, e.changes(1, "once")[:6], 120, false_meal=5)
        self.assertEqual(base[:, 0, 0].tolist(), [59, 54, 58, 57, 0, 103])
        self.assertTrue(torch.equal(base[:5], alt[:5]))
        self.assertEqual(alt[5, 0, 0], 0)
        first, pair = experiment()
        self.assertEqual(first, base[:5, 0, 0].tolist())
        self.assertEqual([x[1] for x in pair], [103, 0])
        state = d.initial(world, tr.effective(weights, pair[0][0]))
        self.assertEqual(state[-1].shape, (2, 1, 4))
        self.assertFalse(state[-1].any())

    def test_search_retest_repair_and_weights(self):
        cfg = tr.Design(
            rounds=3, warm=1, n=2, validation=2, groups=3, size=4, trips=2, steps=8
        )
        root = RandomStream(237, "cpu", "x")
        parents = tr.variants(cfg, root)[:3].clone()
        proposed = tr.variants(cfg, root, parents)
        self.assertTrue(torch.equal(proposed[:3], parents))
        self.assertFalse(torch.equal(proposed[3:6], parents))
        self.assertTrue(
            torch.equal(
                tr.score(cfg, torch.tensor([[[0.0, 1.0, 5.0]]])),
                torch.tensor([0.0, 1.0, 0.925]),
            )
        )
        with TemporaryDirectory() as temp:

            def fit(mode):
                return tr.fit(Path(temp), 82, "changing", cfg=cfg, mode=mode)

            initial = fit("run")
            self.assertEqual(fit("repeat"), initial)
            self.assertEqual(fit("audit"), initial)
            # All candidates are unable to reach fruit in eight steps. Ties keep the first.
            self.assertEqual(base64.b64decode(initial["winners"]), bytes(9))
            for key, value in (
                ("training", "steady"),
                ("weights", [0.0] * 85),
                ("winners", ""),
                ("choice", 7),
                ("arrival_digest", "short"),
                ("weights", [float("inf")] * 85),
            ):
                with self.assertRaises(ValueError):
                    tr.optimize(82, "changing", cfg=cfg, stored={**initial, key: value})
        for kw in (
            {"steps": 256},
            {"probability": 1.2},
            {"warm": -1},
            {"scale": float("inf")},
        ):
            with self.assertRaises(ValueError):
                tr.Design(**kw)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA graph check")
    def test_capture_reuses_new_inputs(self):
        cfg = tr.Design(n=3, steps=120, groups=2, size=2, trips=3)
        trials = tr.Trials(cfg, "cuda")
        for seed in (3, 5):
            base = tr.pair(3, seed, quantized=True)
            changes = tr.schedule(3, seed, 3, 0.4)
            weights = torch.stack(
                [circuit(f) for f in (360101, 361001, 361005, 361008)]
            ).float()
            answers = trials(base, changes, weights)
            expected = tr.Trials(cfg)(base, changes, weights)
            self.assertTrue(expected.any())
            self.assertTrue(torch.equal(answers, expected))


class Measurement(unittest.TestCase):
    def test_causal_checks_reject_corrupted_traces(self):
        base = torch.arange(4).reshape(4, 1)
        sample = {k: base.repeat(e.LENGTH, 1, 1) for k in e.SWAPS}
        sample["erase"][4:] = base.roll(2, 0)
        e.check_timing(sample)
        for name, idx in (
            ("false_meal", 4),
            ("once", 0),
            ("same", 3),
            ("three", 1),
            ("erase", 6),
        ):
            rows = sample[name].clone()
            rows[idx, 0, 0] += 1
            with self.assertRaises(ValueError):
                e.check_timing({**sample, name: rows})

    def test_browser_and_paper_recomputed_from_raw_records(self):
        data = load(tr.ROOT / "trials.json.gz")
        summary, pairs, series = report.summarize(data)
        self.assertEqual(summary, load(tr.ROOT / "summary.json"))
        self.assertEqual(len(series), 54 * 12 * 5)
        self.assertEqual(summary["primary"]["positive"], 21)
        self.assertEqual(summary["primary"]["points"], 28.41796875)
        fixed = [
            x
            for x in pairs
            if not x["development"] and x["changing_erasure_changes"] == 0
        ]
        self.assertEqual(
            [x["seed"] for x in fixed], [361002, 361011, 361013, 361014, 361023]
        )
        self.assertTrue(
            all(
                x["difference_points"] > 0 and x["changing_recovery"] == 50.0
                for x in fixed
            )
        )
        self.assertEqual(json.loads(json.dumps(export())), load(OUT))
        for seed in tr.PILOTS + tr.SEEDS:
            a, b = [
                tr.validate(load(tr.path(tr.ROOT, seed, k)), seed, k)
                for k in tr.HISTORY
            ]
            prefix = tr.DEFAULT.warm * tr.DEFAULT.groups
            self.assertEqual(a[:prefix], b[:prefix])
            self.assertNotEqual(a, b)
        data["times"]["steady-360101"]["once"] = "AA=="
        with self.assertRaises(ValueError):
            report.summarize(data)
