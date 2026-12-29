"""Fresh training starts and interventions on the first free command."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from alife.experiments import heading as e
from alife.experiments.archive import load, save
from tests.test_exploration import SMALL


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
