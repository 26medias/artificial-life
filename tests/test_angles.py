"""Verify the hidden inherited geometry, full pedigrees and replay boundary."""

import base64
import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from alife.experiments import angles as a
from alife.experiments.archive import load, save
from tools import angles_report as report


class AngleTests(unittest.TestCase):
    cfg = a.Design(populations=2, size=8, transitions=2, steps=6, fresh=10)
    seed = 187102

    def test_fixed_shapes_and_mutation_only_at_birth(self):
        cfg = self.cfg
        g = a.founders(cfg)
        for row in g:
            self.assertEqual(row.bincount().tolist(), [2] * 4)
        # Give one parent per group all the reproductive weight.
        span = torch.zeros_like(g)
        span[0, 3] = 10
        span[1, 4] = 20
        for rate in (0, 1):
            new, parents = a.reproduce(g, span, 0, replace(cfg, mutation=rate))
            self.assertTrue((parents[0] == 3).all() and (parents[1] == 4).all())
            changed = new != g.gather(1, parents)
            self.assertEqual(int(changed.sum()), rate * g.numel())
        for invalid in ({"size": 5}, {"mutation": -1}, {"steps": 256}):
            with self.assertRaises(ValueError):
                replace(cfg, **invalid)

    @torch.inference_mode()
    def test_turning_one_tip_never_exposes_a_trait_or_amount_channel(self):
        model = a.r.h.read(a.r.ROOT, "immediate", self.seed)
        rows = []
        for j in range(4):
            sim = a.engine(model, "eighth", torch.full((16, 1), j))
            s = sim.start(16, seed=456)
            tips = s.groups["bodies"].body["offsets"]
            norms = torch.linalg.vector_norm(tips, dim=-1)
            torch.testing.assert_close(norms, torch.full_like(norms, 1.2))
            cosine = (tips[..., 0, :] * tips[..., 1, :]).sum(-1) / 1.44
            target = torch.deg2rad(torch.full_like(cosine, a.ANGLES[j])).cos()
            torch.testing.assert_close(cosine, target)
            obs = sim(s).records["bodies"].observations
            self.assertEqual(set(obs), {"sites", "internal", "feedback"})
            self.assertEqual(obs["sites"].shape, (16, 1, 2, 6))
            # Keep the material and the body, then remove all food.
            # No signal sent to this policy should reveal the direct change.
            empty = sim.start(16, seed=456)
            empty.fields["stock"].zero_()
            unseen = sim(empty).records["bodies"].observations
            for key in obs:
                self.assertTrue(torch.equal(obs[key], unseen[key]))
            rows.append(obs)
        for row in rows[1:]:
            for k in ("internal", "feedback"):
                self.assertTrue(torch.equal(row[k], rows[0][k]))
            self.assertTrue(
                torch.equal(row["sites"][:, :, 0], rows[0]["sites"][:, :, 0])
            )
            self.assertFalse(
                torch.equal(row["sites"][:, :, 1], rows[0]["sites"][:, :, 1])
            )

    def test_audit_all_births_and_detect_corruption(self):
        cfg = self.cfg
        draws = report.birth_draws(cfg)
        neutral = a.neutral(cfg)
        history, counts = report.inspect(neutral, draws, cfg, neutral=True)
        self.assertEqual(history[0], [0.25] * 4)
        self.assertTrue(all(sum(x) == cfg.size for x in counts))
        with TemporaryDirectory() as d:
            root = Path(d)
            data = a.trial(self.seed, root, cfg)
            for result in data["populations"].values():
                report.inspect(result, draws, cfg)
            for mode in ("replay", "repeat"):
                self.assertEqual(data, a.trial(self.seed, root, cfg, mode=mode))

            path = root / "generations" / f"{self.seed}.json.gz"
            corrupt = load(path)
            family = corrupt["populations"]["quarter"]
            first = family["generations"][0]
            x = bytearray(base64.b64decode(first["parent"]))
            x[0] = (x[0] + 1) % cfg.size
            first["parent"] = base64.b64encode(x).decode("ascii")
            save(path, corrupt)
            with self.assertRaisesRegex(ValueError, "archived parent"):
                report.inspect(family, draws, cfg)
            with self.assertRaisesRegex(ValueError, "replay"):
                a.trial(self.seed, root, cfg, mode="replay")
            with self.assertRaisesRegex(ValueError, "mismatch"):
                a.trial(self.seed, root, replace(cfg, steps=9), mode="repeat")
