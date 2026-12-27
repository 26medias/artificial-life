import json
import math
import shutil
import subprocess
import unittest
from pathlib import Path

import torch

from alife.evaluate import evaluate, load_brain
from alife.export import read_bundle
from alife.world import STEPS, Arena


class ConditioningTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.weights = read_bundle()["cost4"]["seed2"]
        cls.brain = load_brain(cls.weights)

    @torch.no_grad()
    def test_no_danger_label_leak(self):
        w = Arena(2, "cpu")
        w.danger = torch.tensor([[1.0], [-1.0]])
        w.start(torch.ones_like(w.danger))
        w.other = torch.tensor([[0.1, 0.0]]).repeat(2, 1)
        w.speed.fill_(0.05)
        w.target.zero_()
        x = w.observe(self.brain)
        torch.testing.assert_close(x[0], x[1])
        w.step(torch.zeros(2, 2))
        self.assertEqual(w.body.written.tolist(), [[1.0], [0.0]])
        w.start(w.hue)
        self.assertEqual(w.body.pain.sum().item(), 0)
        self.assertEqual(w.body.written.tolist(), [[1.0], [0.0]])

    def test_paired_held_out_lives(self):
        d = evaluate(self.brain, 256, 87654)
        self.assertLess(d["full"]["bite_pct"], 5)
        self.assertGreater(d["amnesia"]["bite_pct"], 95)
        self.assertGreater(d["no_hormones"]["bite_pct"], 95)
        self.assertGreater(d["full"]["safe_food"], d["reversed"]["safe_food"] + 0.25)

    def test_report_consistency(self):
        scores = json.loads(
            Path("docs/scores.js")
            .read_text()
            .strip()
            .removeprefix("const scores = ")
            .removesuffix(";")
        )
        for group, policies in read_bundle().items():
            self.assertEqual(
                scores[group], json.loads(Path(f"results/{group}.json").read_text())
            )
            self.assertEqual(set(scores[group]), set(policies))

    @unittest.skipUnless(
        shutil.which("node"), "Install Node.js for the viewer parity test"
    )
    @torch.no_grad()
    def test_browser_inference_matches_python(self):
        cases = [
            {},
            {"key": 1.0},
            {"key": 1.0, "mode": "no_hormones"},
            {"key": 1.0, "mode": "amnesia"},
            {"key": 1.0, "mode": "hormones_only"},
            {"key": 1.0, "mode": "reversed"},
            {"key": 1.0, "hue": -1.0},
        ]
        js = """
const trial = require('./docs/sim.js');
const [weights, cases] = JSON.parse(require('fs').readFileSync(0, 'utf8'));
console.log(JSON.stringify(cases.map(opts => trial(weights, opts))));
"""
        paths = json.loads(
            subprocess.check_output(
                ["node", "-e", js], text=True, input=json.dumps([self.weights, cases])
            )
        )
        for options, path in zip(cases, paths, strict=True):
            w = Arena(1, "cpu")
            w.danger.fill_(1.0)
            w.start(torch.tensor([[options.get("hue", 1.0)]]))
            w.other = 0.96 * torch.tensor([[math.cos(0.22), math.sin(0.22)]])
            w.speed.fill_(0.052)
            w.target = torch.tensor([[0.15, -0.18]])
            if "key" in options:
                w.body.key = torch.ones(1, 1)
                w.body.written = torch.ones(1, 1)
            for t in range(STEPS):
                w.step(
                    self.brain.actor(w.observe(self.brain, options.get("mode", "full")))
                )
                s = path[t + 1]
                self.assertEqual(w.hit.item(), s["hit"])
                for name in ["pos", "other"]:
                    torch.testing.assert_close(
                        getattr(w, name)[0],
                        torch.tensor(s[name]),
                        rtol=0,
                        atol=2e-4,
                        msg=f"{options} {t} {name}",
                    )
                for name in ["alarm", "stress", "energy", "recall"]:
                    self.assertAlmostEqual(
                        getattr(w.body, name).item(), s[name], delta=2e-4
                    )


if __name__ == "__main__":
    unittest.main()
