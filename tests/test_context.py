import tempfile
import unittest
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import torch

from alife.analysis import routes as a
from alife.core import Layout
from alife.experiments import context as e
from alife.experiments import routes as r
from alife.experiments.archive import load, save
from alife.habitats.routes import SPACES
from alife.learning import routes as learning
from alife.neural.context import Lags, SensoryContext
from alife.neural.routes import RouteController, TransitionMemory

SMALL = a.Design(5, 12, 2)
FIT = replace(learning.FIT, batches=2, batch=8, check=16)


class Context(unittest.TestCase):
    def setUp(self):
        self.layout = Layout(1, 2, torch.device("cpu"))

    def test_each_lag_is_a_previous_command_and_its_own_reading(self):
        window = SensoryContext(2, 3, Lags((1, 2), (1, 2)))
        empty = window.initial(self.layout)
        first = torch.tensor([[[0.0, 3.0], [1.0, 0.0]]])
        second = first.flip(-1)
        key = window.key(empty, first)
        self.assertEqual(key.shape, (1, 2, 12))
        self.assertFalse(key[..., 2:].any())
        one = window.remember(empty, first, torch.tensor([[0, 1]]))
        two = window.remember(one, second, torch.tensor([[2, 1]]))
        self.assertEqual(
            window.key(two, first).tolist(),
            [
                [
                    [0, 1, 1, 0, 0, 1, 0, 0, 1, 1, 0, 0],
                    [1, 0, 0, 1, 1, 0, 0, 1, 0, 0, 1, 0],
                ]
            ],
        )
        self.assertEqual(window.key(empty, first).tolist(), key.tolist())
        self.assertFalse(window.key(one, second)[..., 9:].any())

    def test_same_reading_with_different_arrivals(self):
        window = SensoryContext(2, 2)
        book = TransitionMemory(2, replace(a.SPEC, width=window.width))
        readings = torch.tensor([[[0.0, 1.0], [0.0, 1.0]]])
        one = window.remember(
            window.initial(self.layout), readings, torch.tensor([[1, 1]])
        )
        other = window.remember(one, readings, torch.tensor([[1, 0]]))
        initial = book.observe(
            book.initial(self.layout), window.key(one, readings), self.layout.zeros(2)
        )
        updated = book.observe(
            initial, window.key(other, readings), self.layout.zeros(2)
        )
        self.assertEqual(initial["cursor"].tolist(), [[0, 0]])
        self.assertEqual(updated["cursor"].tolist(), [[0, 1]])

    def test_only_requested_channels_persist(self):
        for name, lags in e.KEYS.items():
            context = SensoryContext(5, 3, lags)
            state = context.initial(self.layout)
            self.assertEqual("commands" in state, bool(lags.commands))
            self.assertEqual("readings" in state, bool(lags.readings))
            key = context.key(state, self.layout.zeros(5))
            self.assertEqual(key.shape[-1], e.variant("32." + name, 3)[0].width)
        for bad in ((1, 1), (-2,), (True,), (0,), (1.2,)):
            with self.assertRaises(ValueError):
                Lags(commands=bad)
        with self.assertRaises(ValueError):
            RouteController(None, 3, a.SPEC, context=SensoryContext(5, 3))
        with self.assertRaises(ValueError):
            SensoryContext(0, 3)
        with self.assertRaises(ValueError):
            context.key(state, self.layout.zeros(4))
        with self.assertRaises(ValueError):
            context.remember(state, self.layout.zeros(5), self.layout.zeros())


class Comparisons(unittest.TestCase):
    def setUp(self):
        self.mixture, self.model, _ = learning.train(307000, FIT)

    def sample(self, device="cpu"):
        return e.simulate(
            self.model, self.mixture, "network.repeated", 307001, SMALL, device
        )

    def test_random_and_exploration_are_paired_and_all_decisions_checked(self):
        record = self.sample()
        report = e.inspect("network.repeated", record, SMALL)
        for mode in e.ARMS:

            def metrics(key, mode=mode):
                return report[mode + "." + key]

            self.assertAlmostEqual(
                float(metrics("correct") + metrics("wrong") + metrics("novel")), 1.0
            )
            self.assertLessEqual(metrics("split"), metrics("novel"))
            self.assertTrue(0 <= metrics("support") <= 1)
            self.assertTrue(
                metrics("random.success").equal(report["32.current.random.success"])
            )
        changed = deepcopy(record)
        del changed["arms"]["32.arrival"]
        with self.assertRaises(ValueError):
            e.inspect("network.repeated", changed, SMALL)
        row = e.unpack(
            record["arms"]["200.two"], record["shared"], SPACES["network"], SMALL
        )
        row["wiring"] = "invalid"
        with self.assertRaises(ValueError):
            e.pack(row, record["shared"], SPACES["network"], SMALL)

    def test_generated_archives_and_replay_reject_changed_settings(self):
        with (
            tempfile.TemporaryDirectory() as path,
            patch.object(e, "SCENES", ("plane.repeated",)),
        ):
            root = Path(path)
            seed = r.SEEDS[-1]
            save(
                root / f"{seed}.json.gz",
                {"settings": r.settings(seed), "encoder": r.fit_encoder(307000, FIT)},
            )
            out = root / "trials"
            report = e.trial(seed, out, root=root, design=SMALL)
            for arg in ("audit", "reproduce"):
                repeat = e.trial(seed, out, root=root, design=SMALL, **{arg: True})
                self.assertTrue(report[e.PRIMARY].equal(repeat[e.PRIMARY]))
            file = out / f"{seed}.json.gz"
            data = load(file)
            data["settings"]["contexts"]["arrival"]["commands"] = []
            save(file, data)
            with self.assertRaises(ValueError):
                e.trial(seed, out, root=root, design=SMALL, audit=True)

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_all_contexts_and_both_capacities_on_gpu(self):
        e.inspect("network.repeated", self.sample("cuda"), SMALL)
