"""Audit sensory transfer and prove a memory reset is selective."""

import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from alife.core import Layout
from alife.experiments import coincidence as c
from alife.experiments import evaluate_nocturnal as ev
from alife.experiments import nocturnal as n
from alife.experiments.archive import load, save
from alife.habitats.vapor import Exposure
from alife.learning.encounters import NavigatorTrainer, batch
from alife.learning.vapor import TrailCourse
from tests.test_vapor import actor


class TransferTests(unittest.TestCase):
    def setUp(self):
        self.task = replace(n.TASK, steps=16, period=2)
        self.model = actor()

    def test_erase_pending_contact_keeps_other_private_state(self):
        layout = Layout(8, 1, torch.device("cpu"))
        trial = ev.conditions(self.task)["dusk"]
        course = TrailCourse(self.task, "cpu", exposure=trial.exposure)
        data, draws = batch(self.task, layout, 713, 0)
        f, b = course.initial(data)
        memory = self.model.initial(layout, {})
        for t in range(trial.prefix):
            x = course.observe(f, b, t)
            decision = self.model.step(x, memory, {}, draw=draws[t])
            memory = decision.memory
            f, b, _ = course.advance(f, b, decision.actions, t)
        x = course.observe(f, b, trial.prefix)
        x["feedback"] = layout.zeros(2)
        x["feedback"][..., 1] = 1.0
        memory["measured"].fill_(True)
        clear = ev.treatment(trial, "clear")
        self.assertEqual(
            [i for i in range(self.task.steps) if clear(i) != "intact"], [trial.prefix]
        )
        erased = self.model.step(x, memory, {}, intervention=clear(trial.prefix))
        silent = self.model.step(x, memory, {}, intervention="no_recall")
        for k in ("occupied", "keys", "effects"):
            self.assertFalse(erased.memory[k].any())
        self.assertTrue(silent.memory["occupied"][..., 0].all())
        for k in ("working", "phase", "pool", "drive", "prior_key"):
            self.assertTrue(torch.equal(erased.memory[k], silent.memory[k]))
        self.assertTrue(torch.equal(erased.signals["logits"], silent.signals["logits"]))

    def test_controls_and_accounting(self):
        original = self.model.odor_axes
        raw = ev.measure(self.model, 511, 12, task=self.task)
        self.assertIs(self.model.odor_axes, original)
        scores = ev.score(raw, 12, task=self.task)
        for stem in ("light", "odor"):
            self.assertEqual(raw[stem + ".intact"], raw[stem + ".reflected"])
        self.assertEqual(
            scores["dusk.intact"]["net"][0], scores["dusk.clear"]["net"][0]
        )
        self.assertEqual(
            scores["dusk.intact"]["net"][0], scores["dusk.reflected"]["net"][0]
        )
        stats = ev.aggregate([scores], repeats=12)
        self.assertEqual(
            stats["contrasts"]["estimates"]["dusk.minus_reflected.net"]["mean"][0], 0
        )
        raw["dusk.clear"]["prefix"] = "0" * 64
        with self.assertRaises(ValueError):
            ev.score(raw, 12, task=self.task)
        raw["dusk.clear"]["prefix"] = raw["dusk.intact"]["prefix"]
        raw["reversal.reflected"]["blocks"][0][7][0] = 2000
        with self.assertRaises(ValueError):
            ev.score(raw, 12, task=self.task)

    def test_training_restore_and_provenance(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            fit = replace(n.FIT, worlds=12, batches=2)
            args = {
                "task": self.task,
                "encoder": c.Training(batches=2, worlds=4),
                "fit": fit,
                "seeds": (167011,),
                "sources": path,
            }
            c.study(path, seeds=[166011], modes=["together"], fit=args["encoder"])
            n.study(path, **args)
            n.study(path, **args, audit=True)
            parms = {**args, "root": path, "design": ev.Design(worlds=8)}
            rows = ev.study(path / "test", **parms)
            self.assertEqual(ev.study(path / "test", **parms, audit=True), rows)
            self.assertEqual(ev.study(path / "test", **parms, reproduce=True), rows)
            counts = path / "test" / "motor-167011.json.gz"
            changed = load(counts)
            changed["observations"]["dusk.intact"]["complete"] = "0" * 64
            save(counts, changed)
            with self.assertRaisesRegex(ValueError, "Replay changed"):
                ev.study(path / "test", **parms, reproduce=True)
            p = path / "motor-167011.json.gz"
            raw = load(p)
            raw["encoders"] = "0" * 64
            save(p, raw)
            with self.assertRaises(ValueError):
                n.study(path, **args, audit=True)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_graph_replays_a_new_sensory_schedule(self):
        cfg = self.task
        fit = replace(n.FIT, worlds=16, batches=6)
        runs = []
        for graph in (False, True):
            m = actor().cuda()
            course = TrailCourse(cfg, "cuda", exposure=Exposure("light", 8))
            trainer = NavigatorTrainer(m, fit, course, anchor=0.2, graph=graph)
            layout = Layout(16, 1, torch.device("cuda"))
            snapshots = []
            for i in range(fit.batches):
                stats = trainer.update(*batch(cfg, layout, 312, i), i)
                snapshots.append({k: v.clone() for k, v in stats.items()})
            runs.append((m.state_dict(), snapshots))
        torch.testing.assert_close(*runs, atol=2e-5, rtol=1e-4)
