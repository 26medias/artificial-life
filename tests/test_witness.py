"""Observation through physical spectra before any personal encounter."""

import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import torch

from alife.analysis import witness as a
from alife.core import Controller, Decision, Layout
from alife.experiments import evaluate_witness as check
from alife.experiments import witness as e
from alife.experiments.archive import load
from alife.habitats import witness as h
from alife.neural.transitions import TransitionField

OBSERVER, FEEDERS = h.OBSERVER, h.FEEDERS
SEED = e.SEEDS[0]
TINY = replace(e.learn.FIT, batches=5, worlds=8)
SCENE = replace(h.DEFAULT, rays=32)


class Fixed(Controller):
    def __init__(self, opened):
        super().__init__()
        self.opened = opened

    def forward(self, observations, memory, genes, rng):
        x = observations["spectrum"]
        return Decision(
            {
                "open": torch.full(
                    x.shape[:2], self.opened, device=x.device, dtype=torch.bool
                )
            }
        )


class Optics(unittest.TestCase):
    def test_materials_hide_receivers_then_both_are_consumed(self):
        cfg = replace(h.DEFAULT, noise=0, background=0)
        engine = h.build(Fixed(True), cfg, debug=True)
        state = engine.start(48, seed=173)
        first = engine(state)
        obs = first.records[OBSERVER].observations
        self.assertEqual(set(obs), {"spectrum"})
        self.assertEqual(obs["spectrum"].shape, (48, 1, 64, 6))
        # At .67 a disc fully occludes the corresponding body.
        view = obs["spectrum"][:, 0]
        matches = (view.unsqueeze(-2) == state.fields["materials"].unsqueeze(1)).all(-1)
        self.assertTrue(matches.any(1).all())
        self.assertTrue((matches.any(-1) | view.eq(0).all(-1)).all())
        self.assertFalse(first.records[FEEDERS].events["absorption"].any())
        second = engine(first.state)
        self.assertTrue(second.records[FEEDERS].events["absorption"].all())
        health = second.state.groups[FEEDERS].body["integrity"]
        torch.testing.assert_close(health.sum(1), torch.full((48,), 1.2))
        self.assertFalse(second.state.fields["available"].any())
        third = engine(second.state)
        self.assertFalse(third.records[FEEDERS].events["absorption"].any())
        expected = health.unsqueeze(-1) * state.fields["coatings"]
        view = third.records[OBSERVER].observations["spectrum"][:, 0]
        matches = (view.unsqueeze(-2) == expected.unsqueeze(1)).all(-1)
        self.assertTrue(matches.any(1).all())

    def test_only_the_reaction_can_reveal_the_assigned_injury(self):
        def run(mode, flip=False, opened=True):
            engine = h.build(Fixed(opened), mode=mode, debug=True)
            s = engine.start(20, seed=825)
            if flip:
                s = replace(s, fields={**s.fields, "harm": ~s.fields["harm"]})
            images = []
            for t in range(h.DEFAULT.steps):
                step = engine(s)
                s = step.state
                images.append(step.records[OBSERVER].observations["spectrum"])
                if t < h.DEFAULT.offer or not opened:
                    self.assertFalse(step.records[OBSERVER].events["absorption"].any())
                    self.assertFalse(s.groups[OBSERVER].body["balance"].any())
            return torch.stack(images), s.groups[OBSERVER].body["balance"]

        seen, y = run("visible")
        other, z = run("visible", True)
        self.assertTrue(y.equal(-z) and y.abs().eq(1).all())
        self.assertTrue(seen[:2].equal(other[:2]))
        self.assertTrue(seen[4:].equal(other[4:]))
        self.assertFalse(seen[2:4].equal(other[2:4]))
        self.assertTrue(run("constant")[0].equal(run("constant", True)[0]))
        reversed_light, z = run("reverse")
        self.assertTrue(seen.equal(run("visible", opened=False)[0]))
        self.assertTrue(reversed_light.equal(other))
        self.assertTrue(y.equal(z))
        self.assertTrue(seen[2:].equal(run("unrelated")[0][2:]))
        rotated = run("rotated")[0]
        self.assertTrue(seen[:2].equal(rotated[:2]) and seen[4:].equal(rotated[4:]))

    def test_coverage_and_sensor_limits(self):
        for kwargs in (
            {"delay": -1},
            {"rays": 2},
            {"lateral": 0.23},
            {"noise": float("nan")},
        ):
            with self.assertRaises(ValueError):
                h.Scene(**kwargs)
        with self.assertRaises(ValueError):
            h.build(Fixed(False), mode="invalid")
        for lateral in (0.0, 0.2, 0.22):
            cfg = replace(SCENE, lateral=lateral, delay=0)
            engine = h.build(Fixed(True), cfg)
            s = engine.start(40, seed=830)
            for t in range(cfg.steps):
                step = engine(s)
                s = step.state
                self.assertTrue(
                    (step.records[FEEDERS].events["absorption"] == (t == 1)).all()
                )
            with self.assertRaises(ValueError):
                engine(s)


class Association(unittest.TestCase):
    def test_read_before_write_and_permutation_symmetry(self):
        layout = Layout(3, 2, torch.device("cpu"))
        model = TransitionField()
        state = model.initial(layout, 9)
        g = torch.Generator().manual_seed(910)
        a, b = torch.rand((2, 3, 2, 9, 6), generator=g)
        perm = torch.randperm(9, generator=g)
        _, _, first, record = model(a, state)
        self.assertFalse(first["links"].any())
        self.assertFalse(record["writes"].any())
        _, read, second, signal = model(b, first)
        self.assertFalse(read.any())
        self.assertTrue(second["links"].abs().sum() > 0)
        self.assertTrue((signal["writes"].sum(-1) <= 1).all())
        swapped = {**first, "previous": first["previous"][..., perm, :]}
        _, _, other, _ = model(b[..., perm, :], swapped)
        torch.testing.assert_close(other["links"], second["links"])
        _, read, _, _ = model(a, second)
        self.assertTrue(read.abs().sum() > 0)
        self.assertFalse(state["ready"].any())
        with self.assertRaises(ValueError):
            model(a[..., :5, :], first)

    def test_only_received_feedback_reinforces_a_motor_command(self):
        logp = torch.tensor([[[1.0, 2.0, 3.0]], [[2.0, 3.0, 4.0]]], requires_grad=True)
        signals = {
            "log_prob": logp,
            "value": torch.zeros_like(logp),
            "entropy": torch.zeros_like(logp),
            "reconstruction": torch.zeros_like(logp),
        }
        net = torch.tensor([[[0.0, 0.0, 0.0]], [[1.0, 0.0, -1.0]]])
        life = SimpleNamespace(
            signals=signals, events={"net": net, "absorption": net != 0}
        )
        loss, _ = e.learn.objective(life, TINY)
        loss.backward()
        torch.testing.assert_close(logp.grad, -net / 3)

    def test_trained_observer_is_reproducible_and_begins_empty(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            opt = {"out": root, "scene": SCENE, "seeds": [SEED], "fit": TINY}
            e.study(**opt)
            e.study(**opt, audit=True)
            e.study(**opt, reproduce=True)
            brain = e.read(SEED, policies=root, scene=SCENE, fit=TINY)
            self.assertFalse(brain.training)
            init = e.create(SEED, SCENE)
            self.assertFalse(
                brain.field.writer[0].weight.equal(init.field.writer[0].weight)
            )
            start = h.build(brain, SCENE).start(12)
            self.assertFalse(start.groups[OBSERVER].memory["links"].any())
            bad = load(root / f"{SEED}.json.gz")["policy"]
            bad["curve"][0]["net"] = 5
            with self.assertRaisesRegex(ValueError, "training curve"):
                e.validate(bad, SEED, scene=SCENE, fit=TINY)

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_eager_and_captured_training_agree(self):
        opt = {"seed": SEED, "scene": SCENE, "fit": TINY, "device": "cuda"}
        for paired in (False, True):
            opt["fit"] = replace(TINY, paired=paired)
            self.assertEqual(e.train(**opt), e.train(**opt, graph=True))


class Comparisons(unittest.TestCase):
    def test_complementary_assignment_preserves_all_other_draws(self):
        fit = replace(TINY, paired=True)
        engine = h.build(e.create(SEED, SCENE), SCENE)
        batch = e.learn.schedule(engine, SEED, SCENE, fit)
        start, draws = batch(2)
        state = start.state
        self.assertEqual(state.worlds, fit.worlds)
        for k, v in state.fields.items():
            first, second = v.chunk(2)
            self.assertTrue(first.equal(~second if k == "harm" else second))
        for key, v in draws.series.items():
            self.assertEqual(draws.signature[key][1][0], fit.worlds)
            left, right = v.chunk(2, 1)
            self.assertTrue(left.equal(right))
        self.assertFalse(
            batch(3)[0].state.fields["materials"].equal(state.fields["materials"])
        )
        start.copy_(batch(3)[0])
        draws.copy_(batch(3)[1])
        with self.assertRaises(ValueError):
            replace(fit, worlds=5)

    def test_one_matrix_reverses_the_decision_law(self):
        brain = e.create(SEED)
        engine = a.apparatus(brain, "visible", "cpu")
        state, draws = a.before_offer(engine, 12, 22312)
        plain = a.offer(engine, state, draws)
        changed = a.intervene(state, "exchange")
        self.assertIs(changed.fields, state.fields)
        self.assertIs(changed.groups[OBSERVER].body, state.groups[OBSERVER].body)
        for key in ("previous", "ready"):
            self.assertIs(
                changed.groups[OBSERVER].memory[key], state.groups[OBSERVER].memory[key]
            )
        exchanged = a.offer(engine, changed, draws)
        self.assertGreater(float((plain[0, :, 0] - plain[1, :, 0]).abs().max()), 0)
        torch.testing.assert_close(plain.flip(0)[..., :2], exchanged[..., :2])
        self.assertTrue(plain.flip(0)[..., 2].equal(-exchanged[..., 2]))
        erased = a.offer(engine, a.intervene(state, "erase"), draws)
        self.assertTrue(erased[0, :, 0].equal(erased[1, :, 0]))
        self.assertTrue(plain.equal(a.offer(engine, state, draws)))
        with self.assertRaises(ValueError):
            a.intervene(state, "all")

    def test_counterfactual_audit_checks_distributions_actions_and_returns(self):
        trial = a.Design(2, 10)
        records = a.sample(e.create(SEED), trial, SEED + 1000)
        metrics = a.inspect(records, trial)
        self.assertEqual(metrics["constant.distance"], 0)
        self.assertEqual(metrics["erase.distance"], 0)
        self.assertGreater(metrics["visible.distance"], 0)
        for key in ("p", "open", "net"):
            wrong = {
                **records["visible"],
                key: records["visible"]["net" if key != "net" else "open"],
            }
            with self.assertRaises(ValueError):
                a.inspect({**records, "visible": wrong}, trial)
        with self.assertRaisesRegex(ValueError, "removal"):
            a.inspect({**records, "constant": records["visible"]}, trial)
        with self.assertRaisesRegex(ValueError, "invert"):
            a.inspect({**records, "exchange": records["visible"]}, trial)
        with self.assertRaises(ValueError):
            a.inspect({}, trial)
        with self.assertRaises(ValueError):
            a.Design(batches=0)

    def test_archives_bind_trials_to_the_training_sample(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            opt = {"seeds": [SEED], "fit": replace(TINY, paired=True), "out": root}
            e.study(**opt)
            with self.assertRaisesRegex(ValueError, "training settings"):
                e.read(SEED, policies=root, fit=TINY)
            exp = check.experiment(root, opt["fit"])
            args = {
                "out": root / "evaluation",
                "seeds": [SEED],
                "design": a.Design(1, 4),
            }
            ref = exp.study(**args)
            self.assertEqual(exp.study(**args, audit=True), ref)
            self.assertEqual(exp.study(**args, reproduce=True), ref)
            with self.assertRaisesRegex(ValueError, "comparison"):
                exp.study(**{**args, "design": a.Design(1, 6)}, resume=True)

    def test_sampling_comparison_uses_identical_test_draws(self):
        from alife.experiments.archive import save
        from tools.compare_witness import compare
        from tools.record_witness import record

        with TemporaryDirectory() as folder:
            root = Path(folder)
            design = a.Design(1, 8)
            for paired, where in ((False, root), (True, root / "paired")):
                fit = replace(TINY, paired=paired)
                policies = where / "policies"
                e.study(out=policies, seeds=[SEED], fit=fit)
                check.experiment(policies, fit).study(
                    out=where / "evaluation", seeds=[SEED], design=design
                )
            metrics = compare(root, SEED, fit=TINY, design=design)
            replay = record(root, SEED, "cpu", count=3, design=design, fit=TINY)
            self.assertEqual(len(replay["worlds"]), 3)
            first = replay["worlds"][0]
            self.assertEqual(len(first["hits"]["probe"]), 64)
            self.assertNotIn("harm", first)
            self.assertEqual(set(replay["models"]), {"independent", "paired"})
            for model in replay["models"].values():
                safe, harmful = model["reference"]["visible"]
                self.assertEqual(len(safe), 3)
                self.assertNotIn("field.codec.2.weight", model["weights"])
                self.assertEqual(model["reference"]["exchange"], [harmful, safe])
            with self.assertRaisesRegex(ValueError, "prefix"):
                record(root, SEED, "cpu", count=9, design=design, fit=TINY)
            self.assertEqual(
                metrics["difference.visible.gap"],
                metrics["paired.visible.gap"] - metrics["independent.visible.gap"],
            )
            path = root / "paired" / "evaluation" / f"{SEED}.json.gz"
            sample = load(path)
            sample["records"]["draw"] = ""
            save(path, sample)
            with self.assertRaisesRegex(ValueError, "Unmatched test draws"):
                compare(root, SEED, fit=TINY, design=design)
            with self.assertRaisesRegex(ValueError, "measurements"):
                record(root, SEED, "cpu", count=3, design=design, fit=TINY)
