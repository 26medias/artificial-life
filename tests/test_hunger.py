import tempfile
import unittest
from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import torch

from alife.core import Layout, RandomStream, select
from alife.experiments import hunger as h
from alife.habitats.current import Flow
from alife.habitats.reserves import Meal, build
from alife.learning.reserves import Life, batch, objective, rollout
from alife.neural.appraisal import Appraisal
from alife.physiology import Reserves

SEED = 187003
CFG = replace(h.DEFAULT, steps=9)
FIT = replace(h.FIT, batches=4, worlds=8)
LAYOUT = Layout(8, 2, torch.device("cpu"))


class Physiology(unittest.TestCase):
    def test_independent_positive_starts_and_fractional_measurements(self):
        law = Reserves(capacity=9, strength=13)
        starts = law.start(LAYOUT, RandomStream(SEED, "cpu"))
        self.assertEqual(starts.shape, (8, 2, 2))
        self.assertTrue(starts.min() >= 1)
        self.assertTrue(law.sense(starts).max() <= 1.0)
        observed = law.sense(torch.tensor([[9.0, 13.0], [3.0, 13.0]]))
        torch.testing.assert_close(observed, torch.tensor([[1.0, 1.0], [1 / 3, 1.0]]))
        with self.assertRaises(ValueError):
            Reserves(repair=-1)
        with self.assertRaises(ValueError):
            Meal(damage=-1)

    def test_meal_recovers_fuel_even_if_it_causes_injury(self):
        meal = Meal()
        active = torch.tensor([True, True, True, True, False])
        old = torch.tensor(
            [[1.0, 5.0], [1.0, 4.0], [2.0, 8.0], [12.0, 12.0], [1.0, 1.0]]
        )
        effects = torch.tensor([[[1.0, 0.0], [0.0, 1.0]]]).repeat(5, 1, 1)
        stores, alive, outcome = meal.settle(
            old, active, effects, torch.tensor([2, 2, 0, 1, 1])
        )
        self.assertEqual(stores.tolist(), [[4, 1], [4, 0], [0, 9], [12, 12], [1, 1]])
        self.assertEqual(alive.tolist(), [True, False, False, True, False])
        self.assertEqual(outcome.tolist(), [[0, 1], [0, 1], [0, 0], [1, 0], [0, 0]])
        with self.assertRaises(ValueError):
            meal.stores.settle(old, active, old[0], old[:, 0])

    def test_recorded_lives_stop_at_first_depletion(self):
        brain = h.create("latent", SEED)
        life, draws = batch(CFG, h.MEAL, LAYOUT, SEED, 1)
        history = rollout(
            brain, h.MEAL, life, draws, forced=torch.zeros_like(draws, dtype=torch.long)
        )
        self.assertFalse(history["feedback"].any())
        self.assertTrue(torch.equal(history["active"][1:], history["alive"][:-1]))
        self.assertTrue(
            torch.equal(history["active"].sum(0), life.reserves[..., 0].div(2).ceil())
        )
        self.assertFalse(history["alive"][-1].any())
        loss, stats = objective(history, FIT)
        self.assertTrue(torch.isfinite(loss))
        self.assertEqual(float(stats["sampled"]), 0.0)
        self.assertFalse(
            (
                history["after"][1:][~history["active"][1:]]
                != history["after"][:-1][~history["active"][1:]]
            ).any()
        )


class Interoception(unittest.TestCase):
    def test_hold_concentrations_to_block_current_internal_readings(self):
        brain = h.create("latent", SEED)
        memory = brain.initial(LAYOUT, {})
        data = {"sites": LAYOUT.full(0.3, 3, 6), "feedback": LAYOUT.zeros(2)}
        a = brain.step({**data, "internal": LAYOUT.full(0.1, 2)}, memory)
        b = brain.step({**data, "internal": LAYOUT.full(0.9, 2)}, memory)
        mixed = brain.step(
            {**data, "internal": LAYOUT.full(0.9, 2)},
            memory,
            levels=a.signals["levels"],
        )
        self.assertFalse(torch.equal(a.signals["levels"], b.signals["levels"]))
        self.assertTrue(
            torch.equal(a.signals["probability"], mixed.signals["probability"])
        )
        self.assertTrue(torch.equal(a.signals["recall"], b.signals["recall"]))
        self.assertTrue(torch.equal(mixed.memory["history"], b.memory["history"]))
        with self.assertRaises(ValueError):
            brain.step(data, memory)
        with self.assertRaises(ValueError):
            Appraisal(internal=-1)

    @torch.inference_mode()
    def test_fast_training_rollout_matches_engine_including_deaths(self):
        for internal in (True, False):
            model = h.create("latent", SEED)
            model.greedy = True
            engine = build(model, CFG, slots=2, debug=True, internal=internal)
            state = engine.start(8, seed=SEED)
            flow = Flow(**{k: x.transpose(0, 1) for k, x in state.fields.items()})
            life = Life(flow, state.groups["bodies"].body["reserves"])
            results = rollout(model, h.MEAL, life, None, internal=internal)
            for i in range(CFG.steps):
                step = engine(state)
                item = step.records["bodies"]
                live = state.groups["bodies"].alive
                self.assertEqual(
                    set(item.observations), {"internal", "sites", "feedback"}
                )
                self.assertTrue(
                    torch.equal(
                        item.observations["internal"],
                        select(live, results["report"][i]),
                    )
                )
                self.assertTrue(
                    torch.equal(results["choice"][i], item.actions["intake"])
                )
                self.assertTrue(
                    torch.equal(results["feedback"][i], item.events["touch"])
                )
                self.assertTrue(
                    torch.equal(select(live, results["after"][i]), item.events["after"])
                )
                self.assertTrue(
                    torch.equal(results["alive"][i], step.state.groups["bodies"].alive)
                )
                for k in ("probability", "levels", "recall"):
                    torch.testing.assert_close(
                        item.signals[k], select(live, results[k][i])
                    )
                state = step.state
            with self.assertRaises(ValueError):
                engine(state)

    def test_no_signal_from_meals_never_taken(self):
        brain = h.create("latent", SEED)
        life, draws = batch(CFG, h.MEAL, LAYOUT, SEED, 1)
        alternative = replace(
            life, flow=replace(life.flow, consequences=life.flow.consequences.flip(-1))
        )
        forced = torch.zeros_like(draws, dtype=torch.long)
        a = rollout(brain, h.MEAL, life, draws, forced=forced)
        b = rollout(brain, h.MEAL, alternative, draws, forced=forced)
        torch.testing.assert_close(a, b, rtol=0, atol=0)

    def test_archived_weights_and_kinetics(self):
        for mode in h.MODES:
            options = {"cfg": CFG, "fit": replace(FIT, batches=1)}
            data = h.train(mode, SEED, **options)
            h.validate(data, mode, SEED, **options)
            wrong = deepcopy(data)
            wrong["weights"]["regulator.kinetics.retention"][0] = 0.41
            with self.assertRaises(ValueError):
                h.validate(wrong, mode, SEED, **options)
        with tempfile.TemporaryDirectory() as path:
            config = {
                "seeds": h.SEEDS[:1],
                "modes": ("latent",),
                "out": Path(path),
                **options,
            }
            h.study(**config)
            h.study(**config, audit=True)
            h.study(**config, reproduce=True)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_captured_updates_preserve_trajectories(self):
        for mode in ("grounded", "unfelt", "immediate"):
            options = {"device": "cuda", "cfg": CFG, "fit": FIT}
            self.assertEqual(
                h.train(mode, SEED, **options),
                h.train(mode, SEED, graph=True, **options),
            )
