import unittest
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from torch import nn

from alife.core import Layout
from alife.experiments import addressing as experiment
from alife.experiments.appraisal import export
from alife.experiments.archive import save
from alife.habitats.current import Current
from alife.learning.appraisal import batch, rollout
from alife.neural.appraisal import Appraisal


class AddressTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(1430)
        self.models = {host: Appraisal(mode=host) for host in experiment.HOSTS}
        self.shape = Layout(5, 1, torch.device("cpu"))
        self.design = experiment.Design(pairs=33, lives=5, walkers=3, horizon=4)

    @torch.no_grad()
    def test_same_address_replays_every_measurement(self):
        flow, draws = batch(Current(steps=11), self.shape, 11, 0)
        for name, host in self.models.items():
            copy = experiment.transplant(name, name, self.models)
            a, b = rollout(host, flow, draws), rollout(copy, flow, draws)
            torch.testing.assert_close(a, b, rtol=0, atol=0)
            self.assertIsNot(host.codec[0].weight, copy.address_encoder[0].weight)
            self.assertIsNone(host.address_encoder)

    @torch.no_grad()
    def test_replacement_only_changes_keys_before_recall(self):
        a = self.models["latent"]
        b = experiment.transplant("latent", "grounded", self.models)
        flow, _ = batch(Current(steps=2), self.shape, 24, 0)
        obs = {"sites": flow.surfaces[0], "feedback": self.shape.zeros(2)}
        opening = self.shape.full(2, dtype=torch.long)
        baseline = a.step(obs, a.initial(self.shape, {}), forced=opening)
        swap = b.step(obs, b.initial(self.shape, {}), forced=opening)
        torch.testing.assert_close(baseline.signals, swap.signals)
        torch.testing.assert_close(
            baseline.memory, {k: swap.memory[k] for k in baseline.memory}
        )
        self.assertFalse(
            torch.equal(swap.memory["previous"], swap.memory["previous_key"])
        )
        now = {"sites": flow.surfaces[1], "feedback": flow.consequences[0, ..., 1, :]}
        old = a.step(now, baseline.memory, forced=opening)
        new = b.step(now, swap.memory, forced=opening)
        for k in ("drive", "levels", "forecast", "reconstruction"):
            torch.testing.assert_close(old.signals[k], new.signals[k])
        self.assertFalse(torch.equal(old.signals["recall"], new.signals["recall"]))
        expected = torch.nn.functional.normalize(swap.memory["previous_key"], dim=-1)
        torch.testing.assert_close(new.memory["keys"][..., 0, :], expected)
        self.assertFalse(new.memory["keys"][..., 1:, :].any())

    def test_separate_encoder_trains_and_refusals_leave_store_empty(self):
        model = Appraisal(address_encoder=nn.Linear(6, 10))
        flow, _ = batch(Current(steps=3), self.shape, 72, 0)
        refuse = torch.zeros(3, *self.shape.shape, dtype=torch.long)
        empty = rollout(model, flow, None, forced=refuse)
        self.assertFalse(empty["recall"].any())
        record = rollout(model, flow, None, forced=refuse + 1)
        record["recall"].sum().backward()
        grad = model.address_encoder.weight.grad
        self.assertTrue(grad.isfinite().all() and grad.abs().sum() > 0)
        with self.assertRaises(ValueError):
            export(None, model, {})
        with self.assertRaises(ValueError):
            rollout(Appraisal(address_encoder=nn.Linear(6, 4)), flow, None)

    def test_closed_path_and_repeat(self):
        model = experiment.transplant("fixed", "grounded", self.models)
        with torch.inference_mode():
            data = experiment.probe(model, self.design, "cpu")
            empty = experiment.probe(model, self.design, "cpu", blocked=True)
        self.assertAlmostEqual(
            experiment.probe_metrics(data, self.design)["repeat"]["strength"],
            1 / 1.1,
            places=5,
        )
        metrics = experiment.probe_metrics(empty, self.design)
        self.assertEqual(metrics["fresh"]["preference"], 0)
        self.assertEqual(metrics["repeat"]["strength"], 0)

    @torch.inference_mode()
    def test_ledger_roundtrip_preserves_port_and_outcome(self):
        flow, draws = batch(Current(), self.shape, 85, 0)
        journal = rollout(self.models["grounded"], flow, draws)
        data = experiment.pack(journal)
        codes = experiment.unpack(data, self.design, 2)
        torch.testing.assert_close((codes + 1) // 2, journal["choice"][..., 0].T)
        torch.testing.assert_close(codes % 2, journal["feedback"][..., 0, 0].T.long())
        self.assertTrue((codes >= 3).any())
        with self.assertRaises(ValueError):
            experiment.unpack(data, self.design, 1)
        data[0][0] = 5**16
        with self.assertRaises(ValueError):
            experiment.unpack(data, self.design, 2)

    def test_audit_requires_contrasts_and_separates_engineering_fit(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            meta = {
                "design": experiment.asdict(self.design),
                "pilot": experiment.PILOT,
                "seeds": [experiment.PILOT, 7],
            }
            summaries = []
            packet = {
                "design": meta["design"],
                "records": experiment.record(self.models, self.design),
            }
            for seed in meta["seeds"]:
                packet["seed"] = seed
                save(root / f"{seed}.json.gz", packet)
                summaries.append(experiment.check(packet, self.design, seed))
            meta["records"] = summaries
            meta["summary"] = experiment.summarize(summaries)
            self.assertEqual(meta["summary"]["seeds"], [7])
            save(root / "summary.json", meta)
            self.assertEqual(experiment.audit(root), 2)
            corrupted = deepcopy(packet)
            corrupted["records"]["fixed"]["grounded"]["probe"]["fresh"][0][2] = 0.5
            save(root / "7.json.gz", corrupted)
            with self.assertRaises(ValueError):
                experiment.audit(root)


if __name__ == "__main__":
    unittest.main()
