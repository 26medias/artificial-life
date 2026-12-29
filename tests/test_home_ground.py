from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase, skipUnless
from unittest.mock import patch

import torch

from alife.analysis import home_ground as test
from alife.analysis import lineages
from alife.analysis.measurements import decode, encode
from alife.experiments import disposition as d
from alife.experiments import home_ground as study
from alife.habitats.nursery import GROUP
from alife.learning.segments import trace_blocks
from tests.test_risk import model

DESIGN = d.n.Design(3, 4, 6, (8, 16), 4)


def ancestry():
    alive = torch.tensor([[False, True, False, False], [False] * 4, [True] * 4])
    weights = torch.arange(12 * 18).reshape(3, 4, 3, 6).float() / 200
    genes = {"connections": weights * alive[..., None, None], "marker": -weights}
    return SimpleNamespace(
        donors=lambda: (alive, genes),
        spectra=torch.eye(6)[:4].expand(3, 4, 6),
        labels=torch.tensor([[True, False, False, True]] * 3),
    )


class LocalCompetition(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.founders = test.sample(ancestry(), 4, 258201)
        cls.census = d.condition("stable", DESIGN)
        cls.events = test.run(model(), cls.census, cls.founders, 258202, DESIGN)

    def test_inputs_and_slots(self):
        for n in (0, 1, 3, 3.5):
            with self.assertRaises(ValueError):
                test.sample(ancestry(), n, 258201)
        a = {"x": torch.zeros(2, 3)}
        for other, slots in (({}, 6), (a, 5), ({"x": torch.zeros(2, 1)}, 6)):
            with self.assertRaises(ValueError):
                lineages.compete_pairs(a, other, slots=slots)
        self.assertEqual(self.founders.slots[:2].tolist(), [[1, 1], [-1, -1]])
        for reverse in (True, False):
            sim = self.founders.build(
                model(), self.census, "marker", "home", reverse, debug=True
            )
            pop = sim.start(3, seed=258202).groups[GROUP]
            self.assertEqual(pop.size.tolist(), [4, 0, 4])
            self.assertFalse(any(x.any() for x in pop.memory.values()))
            first, second = pop.genes["connections"][:, :4].chunk(2, dim=1)
            use = self.founders.occupied
            torch.testing.assert_close(first[use], -second[use])
            torch.testing.assert_close(
                first[use], self.founders.original[use] * (-1 if reverse else 1)
            )
            self.assertTrue(lineages.members(pop)[use, :2, int(reverse)].all())

    @torch.inference_mode()
    def test_equal_inputs_through_first_contact_and_new_light(self):
        frames = {}
        for ground in test.GROUNDS:
            sim = self.founders.build(
                model(), self.census, "marker", ground, False, debug=True
            )
            s = sim.start(3, seed=258202)
            frames[ground] = s, sim(s).records[GROUP]
        left, a = frames["home"]
        right, b = frames["reversed"]
        fresh, _ = frames["unfamiliar"]
        for k, v in left.fields.items():
            other = right.fields[k]
            torch.testing.assert_close(
                v, ~other if k in ("effects", "positive") else other, rtol=0, atol=0
            )
        self.assertFalse(torch.equal(left.fields["spectra"], fresh.fields["spectra"]))
        for k in ("effects", "positive", "surfaces.position", "surfaces.velocity"):
            torch.testing.assert_close(left.fields[k], fresh.fields[k], rtol=0, atol=0)
        self.assertEqual(
            set(a.observations), {"spectrum", "feedback", "last_touch", "internal"}
        )
        for x, y in (
            (a.actions, b.actions),
            (a.observations, b.observations),
            (a.signals, b.signals),
        ):
            torch.testing.assert_close(x, y, rtol=0, atol=0)

    @torch.inference_mode()
    def test_shared_segment_matches_separate_habitat(self):
        for rival, ground in (
            ("identical", "home"),
            ("marker", "reversed"),
            ("zero", "unfamiliar"),
        ):
            sim = self.founders.build(
                model(), self.census, rival, ground, True, debug=True
            )
            rows = trace_blocks(
                sim, sim.start(3, seed=258202), 16, test.observer(self.census), block=4
            )
            data = test.pack(torch.cat([x for _, x in rows]))
            self.assertEqual(data, self.events["pairs"][rival + "." + ground][1])

    def test_reciprocal_and_extinction(self):
        out = test.summarize(self.events, self.founders, self.census, DESIGN)
        self.assertEqual(out["occupied"], [2])
        self.assertEqual(out["identical.home-reversed.share"], [0, 0])
        self.assertEqual(out["identical.home.conditional"], [0.5, 0.5])
        for a, b, v in zip(
            out["zero.home.conditional"],
            out["zero.reversed.conditional"],
            out[test.MAIN],
            strict=False,
        ):
            self.assertAlmostEqual((a - b) * 2 / 3, v)
        empty = replace(self.founders, slots=torch.full((3, 2), -1))
        small = replace(DESIGN, ticks=(4,))
        trace = test.run(model(), self.census, empty, 258202, small)
        summary = test.summarize(trace, empty, self.census, small)
        self.assertIsNone(summary["zero.home.conditional"])
        self.assertEqual(summary[test.MAIN], [0])

    def test_detect_changed_commands_donors_counts_and_controls(self):
        for key in ("prefix", "slots", "births", "mirror"):
            data = deepcopy(self.events)
            if key == "slots":
                data["slots"][0][0] = 2
            elif key == "prefix":
                data["pairs"]["zero.reversed"][0]["prefix"] = ""
            else:
                target = "identical.home" if key == "mirror" else "marker.reversed"
                row = data["pairs"][target][0]
                events = decode(row["events"], torch.Size((16, 3, 2, 5)))
                if key == "births":
                    events[0, 0, 0, 1] = 1
                else:
                    events[1, 0, 0, 3] += 1
                row["events"] = encode(events)
            with self.assertRaises(ValueError):
                test.summarize(data, self.founders, self.census, DESIGN)

    @skipUnless(torch.cuda.is_available(), "needs CUDA")
    def test_capture(self):
        args = model().cuda(), self.census, self.founders, 258202, DESIGN
        self.assertEqual(test.run(*args), test.run(*args, capture=4))

    def test_source_binding_and_archive(self):
        with (
            TemporaryDirectory() as folder,
            patch.object(d.n.r, "read", return_value=model()),
        ):
            path = Path(folder)
            p = d.SEEDS[0]
            (path / f"history-{p - 38000}.json.gz").write_bytes(b"eye")
            (path / f"buffered-{p}.json.gz").write_bytes(b"motor")
            shared = {"root": path, "policies": path, "seeds": [p]}
            d.study(out=path, design=DESIGN, **shared)
            opts = dict(
                out=path / "test", populations=path, source=DESIGN, ticks=(4,), **shared
            )
            results = study.study(**opts)
            self.assertEqual(results, study.study(audit=True, **opts))
            self.assertEqual(results, study.study(reproduce=True, **opts))
            with self.assertRaises(ValueError):
                study.study(audit=True, **{**opts, "ticks": (8,)})
            with self.assertRaisesRegex(ValueError, "population"):
                study.study(audit=True, seed_offset=300000, **opts)
            repeat = {
                **opts,
                "populations": path / "fresh",
                "out": path / "retest",
                "seed_offset": 300000,
            }
            d.study(
                out=repeat["populations"], design=DESIGN, seed_offset=300000, **shared
            )
            fresh = study.study(**repeat)
            self.assertEqual(fresh, study.study(audit=True, **repeat))
            with self.assertRaises(ValueError):
                study.study(audit=True, **{**repeat, "out": opts["out"]})
