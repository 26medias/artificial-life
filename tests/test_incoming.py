"""Fresh training starts and interventions on the first free command."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from alife.analysis import incoming as a
from alife.analysis.sites import Batch
from alife.experiments import heading as e
from alife.experiments.archive import load, save
from alife.probes.approaches import approach
from tests.test_exploration import SMALL
from tests.test_tiles import models


class Fitting(unittest.TestCase):
    def test_only_new_encoders_and_training_run(self):
        self.assertEqual(len(e.SEEDS), 24)
        self.assertFalse(set(e.h.SEEDS) & set(e.SEEDS))
        self.assertFalse(set(e.routes.SEEDS) & set(e.SENSORS))
        with TemporaryDirectory() as temp:
            path = Path(temp)
            seed = e.SEEDS[0]
            e.encoders(out=path, seeds=[seed])
            e.encoders(out=path, seeds=[seed], reproduce=True)
            actor = e.FITS.train(seed, root=path, fit=SMALL)
            model = e.FITS.validate(actor, seed, root=path, fit=SMALL)
            self.assertEqual(actor["settings"]["supply"], "nearest_at_birth")
            self.assertEqual(sum(x.numel() for x in model.parameters()), 6774)
            with self.assertRaises(ValueError):
                e.FITS.validate(actor, e.h.SEEDS[0], root=path, fit=SMALL)
            encoder = path / f"{e.SENSORS[0]}.json.gz"
            data = load(encoder)
            data["settings"]["seed"] = e.SENSORS[1]
            save(encoder, data)
            with self.assertRaises(ValueError):
                e.restore_sensor(path, e.SENSORS[0])
            with self.assertRaises(ValueError):
                e.FITS.validate(actor, seed, root=path, fit=SMALL)

    @unittest.skipUnless(torch.cuda.is_available(), "heading model training")
    def test_training_captures_the_same_updates(self):
        with TemporaryDirectory() as temp:
            path = Path(temp)
            seed = e.SEEDS[1]
            e.encoders(out=path, seeds=[seed])
            cfg = {"root": path, "device": "cuda", "fit": SMALL}
            self.assertEqual(
                e.FITS.train(seed, **cfg), e.FITS.train(seed, **cfg, graph=True)
            )


class Intervention(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        _, eye, net = models()
        cls.worlds = approach(657, 16)
        cls.actor = a.MotionController(eye, net, 4, 2)
        cls.choices = a.measure(eye, net, cls.worlds)

    @torch.inference_mode()
    def test_exchange_changes_only_scheduled_inputs(self):
        batches = {name: Batch(cases) for name, cases in self.worlds.items()}
        states = {name: b.prepare(self.actor) for name, b in batches.items()}
        b = batches["forward"]
        state = states["forward"]
        donor = batches["side"]
        original = a.incoming(b, state, "both")
        obs, draws = b.frame(
            b.length,
            original.movement - b.errors[b.rows, b.length].unsqueeze(1),
            b.lower,
            b.layout.zeros(2),
        )
        out = self.actor(obs, state, {}, draws)
        self.assertTrue(
            original(self.actor, state, draws, out)
            .actions["motor"]
            .equal(out.actions["motor"])
        )
        results = {}
        for mode in a.TRANSFERS:
            swap = a.incoming(donor, states["side"], mode)
            alt = swap(self.actor, state, draws, out)
            for key, v in out.memory.items():
                if key != "command":
                    self.assertTrue(v.equal(alt.memory[key]))
            self.assertTrue(alt.signals["frame"].equal(out.signals["frame"]))
            changed = (
                (out.signals["comparisons"] != alt.signals["comparisons"])
                .flatten(end_dim=-2)
                .any(0)
            )
            self.assertEqual(
                changed.nonzero().flatten().tolist(),
                {"travel": [3], "flag": [1], "both": [1, 3]}[mode],
            )
            self.assertTrue(alt.memory["command"].equal(alt.actions["motor"]))
            results[mode] = alt.signals["comparisons"]
        self.assertTrue(results["both"][..., 1].equal(results["flag"][..., 1]))
        self.assertTrue(results["both"][..., 3].equal(results["travel"][..., 3]))

    def test_matched_worlds_and_continuous_scoring(self):
        data = a.summarize(self.worlds, self.choices, independent=True)
        self.assertEqual(data["aligned.hide.score"], [0])
        self.assertAlmostEqual(
            data[a.MAIN][0],
            data["side.intact.score"][0]
            - (data["forward.intact.score"][0] + data["reverse.intact.score"][0]) / 2,
        )
        altered = {**self.choices, "forward.identity": ""}
        with self.assertRaisesRegex(ValueError, "self exchange"):
            a.summarize(self.worlds, altered)
        altered = dict(self.choices)
        del altered["side.forward.travel"]
        with self.assertRaises(ValueError):
            a.summarize(self.worlds, altered)

    def test_first_choice_and_site_are_distinct_measures(self):
        # The forced last direction is toward one site only on aligned paths.
        repeated = {}
        for key in a.arms():
            group = self.worlds[key.split(".")[0]]
            straight = torch.tensor([[t.guide[-1]] * a.p.MOVES for t in group])
            repeated[key] = a.encode(straight.expand(4, -1, -1))
        data = a.summarize(self.worlds, repeated, independent=True)
        self.assertEqual(data["forward.intact.first_site"], [1])
        self.assertEqual(data["reverse.intact.second_site"], [1])
        self.assertEqual(data["side.intact.miss"], [1])
        self.assertEqual(data["aligned.intact.continue"], [1])
        self.assertEqual(data["side.intact.initial_correct"], [0])
        self.assertEqual(data[a.MAIN], [0])
