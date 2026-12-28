import tempfile
import unittest
from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import torch

from alife.experiments import evaluate_prospecting as e
from alife.experiments import prospecting as p

TINY = replace(p.DEFAULT, worlds=2, population=8, generations=1, interval=1)
SEED = 180001


class Probes(unittest.TestCase):
    def branch(self):
        runner, forced = e.setup(TINY, SEED, "cpu", 0)
        genes = runner.founders
        worlds, imposed = {}, {}
        for arm in e.LAWS:
            state, draws = runner.start(genes, 0, arm)
            _, worlds[arm] = runner.segment(state, draws, 64)
            if arm in ("poor", "midpoint"):
                at32, _ = runner.segment(state, draws, 32)
                imposed[arm] = e.forced_trial(runner.engine, forced, at32, draws)
        return worlds, imposed

    def test_trial_and_replay_from_actual_trajectories(self):
        worlds, imposed = self.branch()
        rows = e.compare(worlds, imposed, TINY.yields)
        choices = worlds["poor"][..., 1].bool()
        self.assertTrue(
            torch.equal(rows["trial12"][:, 0], choices[32:44].any(0).double().mean(1))
        )
        # Direct execution in rich flow with each meal reading replaced by
        # its poor twin must equal the return from replaying poor choices.
        runner, _ = e.setup(TINY, SEED, "cpu", 0)
        state, draws = runner.start(runner.founders, 0, "midpoint")
        earned = []
        for i in range(64):
            step = runner.engine(state, stream=draws.at(i))
            r = step.records[e.G]
            self.assertTrue(torch.equal(choices[i], r.events["alternative"]))
            earned.append(r.events["received"])
            group = replace(
                step.state.groups[e.G], body={"intake": worlds["poor"][i, ..., 0]}
            )
            state = replace(step.state, groups={e.G: group})
        self.assertTrue(
            torch.equal(
                rows["replay_food"][:, 0], torch.stack(earned).double().sum(0).mean(1)
            )
        )
        worlds["midpoint"] = worlds["midpoint"].clone()
        worlds["midpoint"][32, 0, 0, 2] += 0.25
        with self.assertRaises(ValueError):
            e.compare(worlds, imposed, TINY.yields)

    def test_zero_scores_do_not_respond_to_new_information(self):
        trial, forced = e.setup(TINY, SEED, "cpu", 0)
        _, synapses = p.separate(trial.founders)
        zeros = {k: torch.zeros_like(x) for k, x in synapses.items()}
        row = e.evaluate(trial, forced, zeros, 2)
        data = e.inspect(row, TINY, 2)
        self.assertFalse(data["feedback"].any())
        self.assertFalse(data["response"].any())
        self.assertTrue(torch.equal(data["use_poor"], data["use_midpoint"]))
        self.assertTrue((data["forced_rich"] == 0.5).all())
        altered = deepcopy(row)
        altered["trial12"][0][0] -= 0.1
        with self.assertRaises(ValueError):
            e.inspect(altered, TINY, 2)

    def test_whole_populations_are_paired_and_repeated(self):
        trial, forced = e.setup(TINY, SEED, "cpu", 0)
        _, synapses = p.separate(trial.founders)
        row = e.evaluate(trial, forced, synapses, 1)
        values = {seed: dict.fromkeys(e.COHORTS, row) for seed in p.SEEDS}
        summary = e.summarize(values, design=TINY, repeats=1, bootstrap=12)
        self.assertEqual(summary["units"], TINY.worlds * len(p.SEEDS))
        self.assertEqual(summary["estimates"]["rise-fixed.trial12"]["zero"], [8])
        del values[p.SEEDS[1]]["rise"]
        with self.assertRaises(ValueError):
            e.summarize(values, design=TINY, repeats=1, bootstrap=12)

    def test_saved_outcomes_and_cohorts(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            p.study(path, seeds=p.SEEDS[:1], arms=("rise",), design=TINY)
            options = {
                "out": path / "results",
                "root": path,
                "seeds": p.SEEDS[:1],
                "arms": ("rise", "founders"),
                "repeats": 1,
                "design": TINY,
            }
            e.study(**options)
            e.study(**options, audit=True)
            e.study(**options, reproduce=True)
            with self.assertRaises(ValueError):
                e.study(**{**options, "repeats": 2}, audit=True)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_graph_after_a_shared_prefix(self):
        eager = e.setup(TINY, SEED, "cuda", 0)
        captured = e.setup(TINY, SEED, "cuda", 16)
        _, synapses = p.separate(eager[0].founders)
        self.assertEqual(
            e.evaluate(*eager, synapses, 2), e.evaluate(*captured, synapses, 2)
        )
