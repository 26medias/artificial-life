import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import torch

from alife.core import Layout, RandomStream
from alife.experiments import anticipation as a
from alife.experiments.archive import load
from alife.experiments.evidence import sequence
from alife.habitats.encounters import build, plan
from alife.learning.encounters import Course, NavigatorTrainer, Stimuli, batch

CPU = torch.device("cpu")
SEED = a.SEEDS[0]


class ForecastAction(unittest.TestCase):
    def test_same_actor_start_and_memory_budget(self):
        networks = [a.create(SEED, mode) for mode in a.MODES]
        trainable = [
            {k: v for k, v in model.named_parameters() if v.requires_grad}
            for model in networks
        ]
        for match in trainable[1:]:
            torch.testing.assert_close(trainable[0], match, rtol=0, atol=0)
        self.assertEqual(sum(v.numel() for v in trainable[0].values()), 14080)
        self.assertFalse(any(p.requires_grad for p in networks[0].memory.parameters()))
        for net in networks:
            state = net.initial(Layout(3, 1, CPU), {})
            for value in state.values():
                self.assertFalse(value.any())

    def test_one_body_reads_only_the_current_visible_bearings(self):
        model = a.create(SEED, "adaptive")
        layout = Layout(7, 1, CPU)
        x, y, z = sequence(8143, 0, a.TASK, layout.worlds, 6)
        state = model.initial(layout, {})
        for i in range(5):
            state.update(
                model.memory.write(
                    state, y[:, i : i + 1], z[:, i : i + 1], layout.founders()
                )
            )
        data, _ = batch(a.TASK, layout, 124, 0)
        course = Course(a.TASK, CPU)
        obs = course.eye.observe(*course.initial(data))
        obs["last_touch"] = y[:, 5:6]
        obs["feedback"] = z[:, 5:6]
        obs["spectrum"] = x[:, None, -1:].expand_as(obs["spectrum"]).clone()
        obs["present"].zero_()
        obs["present"][..., 0] = True
        step = model.step(obs, state, {})
        prediction, strength = model.memory(obs["spectrum"], step.memory)
        recall = step.signals["recall"]
        torch.testing.assert_close(
            recall[..., 0, :2], (prediction * strength)[..., 0, :]
        )
        self.assertTrue(step.memory["valid"].sum(-1).eq(6).all())
        self.assertFalse(recall[..., 1:, :].any())
        for change in ("no_spectrum", "no_vision", "no_recall"):
            self.assertFalse(
                model.step(obs, state, {}, intervention=change).signals["recall"].any()
            )
        blocked = model.step(obs, state, {}, intervention="no_feedback")
        self.assertTrue(blocked.memory["valid"].sum(-1).eq(5).all())
        # Change only invisible surfaces.
        obs["spectrum"][..., 1:, :] *= -2
        altered = model.step(obs, state, {})
        torch.testing.assert_close(step.signals, altered.signals)
        model.invert = True
        inverse = model.step(obs, state, {})
        torch.testing.assert_close(inverse.signals["recall"], recall[..., [1, 0, 2]])
        with self.assertRaises(ValueError):
            model.step(obs, state, {"memory_capacity": layout.full(3)})

    @torch.no_grad()
    def test_forecasts_match_ordinary_runtime(self):
        task = replace(a.TASK, steps=31, period=7)
        model = a.create(SEED, "adaptive", task=task)
        model.greedy = True
        sim = build(task, model, debug=True)
        seed = 2283
        state = sim.start(13, seed=seed)
        layout = Layout(13, 1, CPU)
        data = Stimuli(
            plan(task, layout, RandomStream(seed, CPU, "initial", "habitat"))
        )
        run = Course(task, CPU).run(model, data, diagnostics=True)
        for t in range(task.steps):
            result = sim(state)
            record = result.records["subject"]
            state = result.state
            torch.testing.assert_close(record.actions["motor"], run.actions[t])
            torch.testing.assert_close(
                record.signals["recall"], run.signals["recall"][t]
            )
        torch.testing.assert_close(state.groups["subject"].memory, run.memory)
        self.assertTrue(run.memory["valid"].any())
        self.assertGreater(run.memory["scores"].abs().sum().item(), 0)

    def test_save_tiny_training_and_protect_the_projection(self):
        fit = replace(a.FIT, worlds=5, batches=2)
        task = replace(a.TASK, steps=12, period=4)
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            a.study(root, seeds=(SEED,), fit=fit, task=task)
            a.study(root, seeds=(SEED,), fit=fit, task=task, audit=True)
            data = load(root / f"adaptive-{SEED}.json.gz")
            model = a.read(root, "adaptive", SEED, fit=fit, task=task)
            fresh = a.create(SEED, "adaptive", task=task)
            torch.testing.assert_close(
                fresh.memory.state_dict(), model.memory.state_dict(), rtol=0, atol=0
            )
            self.assertFalse(
                torch.equal(fresh.decoder[0].weight, model.decoder[0].weight)
            )
            data["weights"]["memory.project.weight"][0][0] += 0.001
            with self.assertRaises(ValueError):
                a.validate(data, SEED, "adaptive", fit=fit, task=task)
        with self.assertRaises(ValueError):
            a.train(SEED, "adaptive", "cpu", fit=fit, task=task, graph=True)

    @unittest.skipUnless(torch.cuda.is_available(), "Requires CUDA")
    def test_capture_and_normal_training_agree(self):
        task = replace(a.TASK, steps=23, period=6)
        layout = Layout(17, 1, torch.device("cuda"))
        networks = [a.create(SEED, "adaptive").cuda() for _ in range(2)]
        trainers = [
            NavigatorTrainer(
                net, a.FIT, Course(task, "cuda"), anchor=a.FIT.anchor, graph=bool(i)
            )
            for i, net in enumerate(networks)
        ]
        for step in range(6):
            results = [
                trainer.update(*batch(task, layout, 814, step), step)
                for trainer in trainers
            ]
            torch.testing.assert_close(*results)
            torch.testing.assert_close(*(model.state_dict() for model in networks))


class ActionAssay(unittest.TestCase):
    def test_perfect_crossed_score_requires_both_histories(self):
        from alife.experiments import evaluate_anticipation as ev

        assay = ev.Assay(pairs=3, lives=3)
        table = {}
        for sign, cue, key in ev.names():
            expected = [
                (sign == "positive") == x
                for x in (cue.material == "A", cue.speed == "fast")
            ]
            table[key] = {
                "time": [[3 if x else 15] * 3 for x in expected],
                "radial": [[ev.SCALE if x else -ev.SCALE] * 3 for x in expected],
            }
        result = ev.paired_scores([table, table], assay)
        for law in ev.LAWS:
            self.assertEqual(result[f"{law}.crossed.contact"], 1.0)
            self.assertEqual(result[f"{law}.crossed.radial"], 2.0)
            self.assertEqual(result[f"{law}.familiar.contact"], 1.0)
        for data in table.values():
            data["time"][1] = data["time"][0].copy()
        result = ev.paired_scores([table, table], assay)
        self.assertEqual(result["motion.crossed.contact"], -1.0)
        self.assertEqual(result["motion.familiar.contact"], 1.0)
        table["positive.A.slow"]["time"][0][0] = 0
        with self.assertRaises(ValueError):
            ev.paired_scores([table, table], assay)

    @torch.inference_mode()
    def test_intervene_at_return_only(self):
        from alife.experiments import evaluate_anticipation as ev

        probe = ev.Ordered(5, "cpu", "shuffled", True, receptor=a.TASK, seed=154101)
        net = a.create(SEED, "adaptive")
        history = probe.learn(net, "positive")
        self.assertEqual(history.tick, 44)
        self.assertTrue(history.memory["valid"].sum(-1).eq(6).all())
        for arm in ev.BRANCHES:
            branch = ev.condition(history, arm)
            self.assertIs(branch.body, history.body)
            self.assertIs(branch.fields, history.fields)
            for k in history.memory:
                if k not in ("scores", "pool", "drive"):
                    self.assertIs(branch.memory[k], history.memory[k])
            if arm == "swapped":
                torch.testing.assert_close(
                    branch.memory["scores"][5:], history.memory["scores"][:5]
                )
            if arm == "no_regulation":
                self.assertFalse(branch.memory["drive"].any())
                self.assertFalse(branch.memory["pool"].any())
        self.assertTrue(history.memory["scores"].any())

    @torch.inference_mode()
    def test_real_contacts_and_free_life_ledgers(self):
        from alife.experiments import evaluate_anticipation as ev

        assay = ev.Assay(pairs=2, lives=4)
        model = a.create(SEED, "adaptive")
        data = {
            "paired": ev.record_pair(model, "adaptive", assay, "cpu"),
            "lives": ev.record_free(model, "adaptive", assay, "cpu"),
        }
        values = ev.score(data, "adaptive", assay)
        self.assertFalse(model.invert)
        self.assertEqual(set(values["pair"]), set(ev.BRANCHES))
        self.assertEqual(len(values["free"]), 15)
        full = ev.flatten({"adaptive": values})
        self.assertIn("pair.material.crossed.contact.swapped", full)
        self.assertIn("free.mean.stable.net.no_regulation", full)
        row = data["lives"]["motion.stable"]
        mean = sum(u - v - w * a.TASK.cost for u, v, w in row) / len(row)
        self.assertAlmostEqual(mean, full["free.motion.stable.net.adaptive"])
        data["lives"]["motion.stable"][0][1] = 120
        with self.assertRaises(ValueError):
            ev.score(data, "adaptive", assay)
