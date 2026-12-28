import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import torch

from alife.experiments import evaluate_residents as ev
from alife.experiments import residents as r

TINY = r.Protocol(
    r.c.Population(2, 4), steps=4, fit=r.Fit(batches=1, worlds=2, reconstruct=0)
)
MATCH = replace(ev.DEFAULT, population=TINY.population, worlds=3, schedule=(1, 3))
SEED = r.SEEDS[0]


class Evaluation(unittest.TestCase):
    def test_mixed_trials_always_share_ordinary_optics(self):
        cases = ev.treatments()
        self.assertEqual(len(cases), 17)
        for opponent in ev.OPPONENTS:
            normal = cases["vs_" + opponent]
            self.assertEqual(replace(normal, swap=True), cases["swap_" + opponent])
            self.assertEqual(normal.optics, "visible")
            self.assertEqual(normal.second, opponent)
        with self.assertRaises(ValueError):
            ev.Treatment("visible", "dark", "dark")
        with self.assertRaises(ValueError):
            ev.Treatment("visible", swap=True)

    def test_same_controller_cancels_across_founder_assignments(self):
        brain, _ = r.create(SEED, "visible", TINY)
        models = dict.fromkeys(ev.ALL, brain)
        results = {}
        for name, t in ev.treatments().items():
            engine = ev.assemble(models, t, MATCH, debug=True)
            results[name] = r.c.measure(engine, 57, MATCH)
        row = ev.combine(results, MATCH)
        for other in ev.OPPONENTS:
            scores = row["match_" + other]
            self.assertEqual(scores["advantage"], [0.0, 0.0])
            self.assertEqual(scores["first.births"], scores["second.births"])
            self.assertEqual(scores["resident_ticks"], row["visible"]["resident_ticks"])
        report = ev.summarize([row, row], repeats=32)
        self.assertEqual(
            report["intervals"]["estimates"]["match_dark"]["percentiles"],
            [[0.0, 0.0], [0.0, 0.0]],
        )
        with self.assertRaises(ValueError):
            ev.combine({"visible": results["visible"]}, MATCH)
        results["swap_dark"]["founders"] = results["vs_dark"]["founders"]
        with self.assertRaises(ValueError):
            ev.combine(results, MATCH)

    def test_incremental_assays_use_the_same_measurements(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            r.study(path / "fit", seeds=(SEED,), protocol=TINY)
            opts = {
                "root": path / "fit",
                "seeds": (SEED,),
                "design": MATCH,
                "protocol": TINY,
            }
            ev.study(path / "test", actors=("visible", "transfer"), **opts)
            before = (path / "test" / f"visible-{SEED}.json.gz").read_bytes()
            original = ev.study(path / "test", resume=True, **opts)
            self.assertEqual(
                before, (path / "test" / f"visible-{SEED}.json.gz").read_bytes()
            )
            self.assertEqual(original, ev.study(path / "test", audit=True, **opts))
            with self.assertRaises(ValueError):
                ev.study(
                    path / "test",
                    audit=True,
                    **{**opts, "design": replace(MATCH, seed=51)},
                )

    def test_cuda_policies_share_the_sensor_and_keep_private_memories(self):
        if not torch.cuda.is_available():
            self.skipTest("CUDA only")
        models = {k: r.create(SEED, k, TINY)[0] for k in ("visible", "fresh")}
        sim = ev.assemble(models, ev.Treatment("visible", "fresh"), MATCH).to("cuda")
        result = r.c.inspect(r.c.measure(sim, 79, MATCH), MATCH)
        self.assertLess(result["energy_error"], 0.002)
