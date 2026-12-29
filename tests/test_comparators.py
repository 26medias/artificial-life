"""Check matched opportunities for the navigation architecture controls."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from alife.analysis import comparators as a
from alife.analysis.measurements import decode, encode
from alife.analysis.sites import Batch, cases
from alife.core import Layout
from alife.experiments import comparators as e
from alife.experiments import evaluate_comparators as trial
from alife.experiments.archive import load
from alife.habitats.wayfinding import SPACES
from alife.learning.windows import Windows
from tests.test_exploration import SMALL, source
from tests.test_tiles import models

SEED = e.SEEDS[0]
DESIGN = a.Design(4, 4, 4)


def actors():
    mix, eye, net = models()
    systems = {}
    for ground in e.GROUNDS:
        for family in e.ALL:
            brain = net if family == "structured" else e.create(SEED, family=family)
            systems[f"{ground}.{family}"] = e.controller(family)(eye, brain, 4, 2)
    systems["uniform"] = e.MotionController(eye, net, 4, 2, condition="uniform")
    return systems, mix


class Policies(unittest.TestCase):
    def test_inputs_memory_and_budget(self):
        _, eye, full = models()
        for family in e.FAMILIES:
            net = e.create(SEED, family=family)
            self.assertEqual(sum(x.numel() for x in net.parameters()), e.COUNTS[family])
            if family == "lengths":
                for k, v in net.state_dict().items():
                    self.assertTrue(v.equal(full.state_dict()[k]))
            actor = e.controller(family)(eye, net, 4, 2)
            memory = actor.initial(Layout(7, 1, "cpu"), {})
            if family != "lengths":
                self.assertEqual(
                    set(memory),
                    {"command", "hidden"} if family == "recurrent" else {"command"},
                )
            batch = Batch(cases(45, 4, 2, "corner"))
            prepared = batch.prepare(actor)
            invisible = batch.free(actor, prepared, hide=True)
            self.assertTrue(invisible[0::2].equal(invisible[1::2]))
            if family == "recurrent":
                self.assertTrue(prepared["hidden"].any())
                self.assertFalse(memory["hidden"].any())
            if family == "lengths":
                obs, draw, _ = next(batch.guidance())
                out = actor(obs, prepared, {}, draw)
                self.assertFalse(out.signals["comparisons"][..., -2:].any())

    def test_draws_equal_across_brains_and_supply(self):
        mix, eye, net = models()
        reference = None
        for family in e.ALL:
            brain = net if family == "structured" else e.create(SEED, family=family)
            for ground in e.GROUNDS:
                controller = e.controller(family)(eye, brain, 4, 2)
                env = e.tiles.build(
                    SPACES["plane"],
                    mix,
                    controller,
                    motion_noise=0.02,
                    fixed_at_birth=ground == "fixed",
                )
                schedule, draws = Windows(env, 6, 8, SEED)(2)
                fields = schedule.state.fields
                if reference is None:
                    reference = (fields, draws)
                for k in ("sources", "material"):
                    self.assertTrue(fields[k].equal(reference[0][k]))
                self.assertEqual(draws.signature, reference[1].signature)
                for k, v in draws.series.items():
                    self.assertTrue(v.equal(reference[1].series[k]))

    def test_fit_read_replay_and_swapped_checkpoint(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            source(root)
            opt = {"root": root, "fit": SMALL, "seeds": [SEED], "out": root / "test"}
            e.study(**opt)
            e.study(**opt, audit=True)
            e.study(**opt, reproduce=True)
            with self.assertRaises(ValueError):
                e.trainer("recurrent", "fixed").read(
                    SEED,
                    root=root,
                    fit=SMALL,
                    policies=root / "test" / "recurrent-repeated",
                )
            fixed = root / "fixed"
            repeated = root / "repeated"
            e.homing.study(**{**opt, "out": fixed})
            e.homing.prior.study(**{**opt, "out": repeated})
            evaluate = trial.experiment(root / "test", fixed, repeated, SMALL)
            args = {
                "root": root,
                "out": root / "evaluation",
                "count": 6,
                "design": DESIGN,
            }
            scores = evaluate.trial(SEED, **args)
            reference = "nearest.fixed.structured.late_reserve"
            control = "nearest.fixed.recurrent.late_reserve"
            self.assertTrue(
                scores[trial.PRIMARY].equal(scores[reference] - scores[control])
            )
            for op in ("audit", "reproduce", "resume"):
                other = evaluate.trial(SEED, **args, **{op: True})
                for k, v in scores.items():
                    self.assertTrue(v.equal(other[k]), k)
            with self.assertRaisesRegex(ValueError, "Changed"):
                evaluate.trial(SEED, **{**args, "count": 7}, audit=True)
            with self.assertRaisesRegex(ValueError, "Changed"):
                trial.experiment(root / "test", repeated, fixed, SMALL).trial(
                    SEED, **args, audit=True
                )
            data = load(args["out"] / f"{SEED}.json.gz")
            self.assertEqual(len(data["settings"]["models"]), 8)
            self.assertEqual(
                data["settings"]["probes"]["diagonal"]["seed"], SEED + 741000
            )

    def test_audit_every_controller_and_check_that_needs_really_were_hidden(self):
        assay = a.plan(SEED, DESIGN, 6, True)
        data = a.sample(*actors(), assay, {"birth": 7331}, "cpu")
        scores = a.inspect(data, assay, families=e.ALL)
        for k, v in scores.items():
            if ".hide.score" in k:
                self.assertEqual(float(v), 0.0)
        row = data["guided"]["diagonal"]
        key = "fixed.recurrent.hide"
        original = row.pop(key)
        with self.assertRaisesRegex(ValueError, "guided"):
            a.inspect(data, assay, families=e.ALL)
        moves = decode(original, torch.Size([4, 6, 6]))
        moves[0, 0, 0] ^= 1
        row[key] = encode(moves)
        with self.assertRaisesRegex(ValueError, "reserve readings"):
            a.inspect(data, assay, families=e.ALL)
        row[key] = original
        del data["lives"]["repeated.feedforward"]["nearest"]
        with self.assertRaisesRegex(ValueError, "supply"):
            a.inspect(data, assay, families=e.ALL)
        del data["lives"]["uniform"]
        with self.assertRaisesRegex(ValueError, "policy"):
            a.inspect(data, assay, families=e.ALL)

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_evaluation_cuda_capture_preserves_every_world_and_command(self):
        assay = a.plan(SEED, DESIGN, 8, True)
        args = (*actors(), assay, {"birth": 7331}, "cuda")
        ordinary = a.sample(*args)
        captured = a.sample(*args, capture=2)
        self.assertEqual(ordinary, captured)
        a.inspect(captured, assay, families=e.ALL)

    @unittest.skipUnless(
        torch.cuda.is_available(), "matched comparator training on device"
    )
    def test_training_updates_match_cuda_graph(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            source(root)
            for family in e.FAMILIES:
                for ground in e.GROUNDS:
                    trainer = e.trainer(family, ground)
                    kwargs = {"root": root, "device": "cuda", "fit": SMALL}
                    self.assertEqual(
                        trainer.train(SEED, **kwargs),
                        trainer.train(SEED, **kwargs, graph=True),
                    )
