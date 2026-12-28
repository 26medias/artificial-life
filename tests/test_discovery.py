import unittest
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from alife.analysis.ancestry import Descent
from alife.core import Layout
from alife.experiments import discovery as d
from alife.experiments import evaluate_discovery as compare
from alife.experiments import resemblance as m
from alife.experiments import select_resemblance as evo
from alife.experiments.archive import load, save
from alife.neural.navigation import Navigation, Navigator


class AncestryTests(unittest.TestCase):
    def test_two_populations_observe_first_members_on_different_rounds(self):
        a = Descent.start(Layout(2, 4, torch.device("cpu")))
        event = torch.tensor([[True, False, True, False], [False] * 4])
        ids = torch.tensor([[0, 0, 3, 3], [2, 1, 0, 3]])
        b = a.advance(ids, event)
        self.assertEqual(b.first.tolist(), [0, -1])
        self.assertEqual(b.census()["descendants"].tolist(), [2, 0])
        self.assertEqual(b.census()["founders"].tolist(), [2, 4])
        self.assertEqual(b.census()["largest"].tolist(), [2, 1])
        later = torch.tensor([[2, 3, 3, 2], [0, 0, 1, 1]])
        c = b.advance(later, event.logical_not())
        self.assertEqual(c.first.tolist(), [0, 1])
        self.assertEqual(c.census()["descendants"].tolist(), [0, 4])
        self.assertEqual(c.founders.tolist(), [[3, 3, 3, 3], [2, 2, 1, 1]])
        third = c.advance(ids, torch.ones_like(event))
        self.assertEqual(third.first.tolist(), [0, 1])
        self.assertEqual(third.census()["descendants"].tolist(), [0, 4])
        self.assertTrue(a.first.eq(-1).all())
        with self.assertRaises(ValueError):
            a.advance(ids.float(), event)
        with self.assertRaises(ValueError):
            a.advance(ids, event[:, :3])

    def test_ignore_only_the_first_reproductive_advantage(self):
        a = Descent.start(Layout(2, 4, torch.device("cpu")))
        event = torch.tensor([[True, False, True, False], [False] * 4])
        self.assertFalse(d.weights("miss", a, event).any())
        self.assertIs(d.weights("ordinary", a, event), event)
        b = a.advance(a.founders, event)
        hit = torch.ones_like(event)
        self.assertTrue(d.weights("miss", b, hit)[0].all())
        self.assertFalse(d.weights("miss", b, hit)[1].any())

    def test_copy_preserves_founder_vectors_bit_for_bit(self):
        cfg = m.Design(populations=2, members=6)
        _, genes, _, rng = m.foundation(cfg, 0)
        hit = torch.tensor([[True, False, False, False, False, False]] * 2)
        children, parents = m.breed(d.genome_for(cfg, "copy"), genes, cfg, rng, hit)
        for k, values in children.items():
            torch.testing.assert_close(
                values, genes[k][torch.arange(2)[:, None], parents], atol=0, rtol=0
            )

    def test_full_genetic_replay_and_ordinary_controls(self):
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(72)
            brain = Navigator(Navigation())
        c = m.Design(populations=2, members=3, generations=2, period=8)
        assay = m.Assay(brain, c.passage(), "cpu")
        original = evo.lifecycle(c, 0, "stable", assay=assay)
        genes = {k: torch.tensor(v) for k, v in original["descendants"].items()}
        fresh = d.fresh(assay, d.SEED, 0, torch.tensor(original["reference"]), genes)
        ref = {
            "background": original["reference"],
            "genes": original["descendants"],
            "fresh": fresh,
            "hits": torch.tensor([v["hit"] for v in original["events"]]),
        }
        with TemporaryDirectory() as tmp:
            args = (c, 0, "ordinary", (ref, ["a", "b"]), Path(tmp), assay)
            a = d.execute(*args, resume=False, audit=False)
            self.assertEqual(d.execute(*args, resume=False, audit=True), a)
            self.assertEqual(list(a["checkpoints"]), ["2", "8"])
            file = Path(tmp) / "ordinary-503.json.gz"
            packet = load(file)
            for test in ("test", "founders", "largest"):
                corrupt = deepcopy(packet)
                block = corrupt["data"]["checkpoints"]["2"]
                if test == "test":
                    block[test][0][0][0] = not block[test][0][0][0]
                else:
                    block[test][0] += 1
                save(file, corrupt)
                with self.assertRaises(ValueError):
                    d.execute(*args, resume=False, audit=True)
        miss = d.line(c, 0, "miss", ref, assay=assay)
        self.assertEqual(list(miss["checkpoints"]), ["2"])
        with self.assertRaises(ValueError):
            d.line(c, 0, "ordinary", ref, archived=miss)
        rows = {"ordinary": compare.describe(c, a), "miss": compare.describe(c, miss)}
        for mode in ("copy", "double"):
            data = d.line(c, 0, mode, ref, assay=assay)
            rows[mode] = compare.describe(c, data)
        merged = compare.aggregate([rows], [503], c)
        for entry in merged["transitions"].values():
            self.assertEqual(sum(v[0] for v in entry.values()), c.populations)
        self.assertIn("time_vs_copy", merged["comparisons"])
        broken = deepcopy(a)
        broken["checkpoints"]["2"]["major"][0] = 40
        with self.assertRaises(ValueError):
            compare.describe(c, broken)

    def test_first_date_treats_no_contact_separately_from_generation_zero(self):
        x = torch.tensor(
            [[True, False, False], [False, False, True], [True, False, True]]
        )
        self.assertEqual(compare.first_true(x).tolist(), [0, -1, 1])
