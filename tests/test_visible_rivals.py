import unittest
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch

from alife.analysis import visible_rivals as audit
from alife.core import Layout, RandomStream, masked, select
from alife.experiments import risk
from alife.experiments import visible_rivals as study
from alife.experiments.archive import save
from alife.habitats import visible_rivals as h
from alife.neural.risk import AppraisedMotion, RiskSpec
from alife.spatial import Box, Surfaces, cast

SCENE = replace(risk.SCENE, steps=12, rays=24)
SEED = 200003


def model():
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(SEED)
        return AppraisedMotion(risk.looming.create(SEED), RiskSpec(rays=SCENE.rays))


class Visibility(unittest.TestCase):
    def test_exhausted_copy_reveals_a_more_distant_surface(self):
        x = torch.zeros(1, 3, 2)
        scene = Surfaces(
            torch.tensor([[[0.2, 0.0], [0.5, 0.0], [0.8, 0.0]]]),
            torch.zeros_like(x),
            torch.full((1, 3), 0.1),
            torch.eye(3)[None],
            torch.tensor([[False, True, True]]),
        )
        mask = torch.tensor(
            [[[True, True, True], [True, False, True], [True, True, False]]]
        )
        args = (
            Box((4, 4), True),
            scene,
            x,
            x,
            torch.eye(2).expand(1, 3, 2, 2),
            torch.tensor([[1.0, 0]]),
            torch.ones(1, 3),
        )
        options = {"available": mask, "exclude": torch.tensor([[-1, -1, 1]])}
        for chunk in (None, 1, 2, 3):
            vision = cast(*args, chunk=chunk, **options)
            self.assertEqual(
                vision.material[0, :, 0].tolist(), [[0, 1, 0], [0, 0, 1], [0, 0, 0]]
            )
        for invalid in (mask.float(), mask[:, :, :2], mask[:, 0]):
            with self.assertRaises(ValueError):
                cast(*args, available=invalid)

    def set_scene(self, appearance, supply="shared"):
        cfg = replace(h.SCENE, surfaces=1, rays=24)
        sim = h.build(
            model(), cfg=cfg, founders=2, appearance=appearance, supply=supply
        )
        start = sim.start(1, seed=SEED)
        pop = start.groups[h.GROUP]
        pop.body["position"][0] = torch.tensor([[0.748, 1], [0.78, 1]])
        pop.body["material"].zero_()
        pop.body["material"][..., 0] = 1
        fields = start.fields
        fields["available"].fill_(True)
        fields["surfaces.active"].fill_(True)
        fields["surfaces.position"][0, 0] = torch.tensor([1.0, 1.0])
        fields["surfaces.velocity"].zero_()
        fields["surfaces.material"].zero_()
        fields["surfaces.material"][..., 1] = 1
        fields["positive"].fill_(True)
        return sim, start

    @torch.inference_mode()
    def test_seeing_a_peer_and_occlusion_are_distinct(self):
        for appearance, expected in (
            ("visible", [1, 0]),
            ("dark", [0, 0]),
            ("transparent", [0, 1]),
        ):
            sim, state = self.set_scene(appearance)
            state.groups[h.GROUP].body["position"][0, :, 0] = torch.tensor([0.0, 0.5])
            obs = sim(state).records[h.GROUP].observations
            self.assertEqual(
                set(obs), {"spectrum", "internal", "feedback", "last_touch"}
            )
            self.assertEqual(obs["spectrum"][0, 0, 0, :2].tolist(), expected)

    @torch.inference_mode()
    def test_same_paths_but_only_one_shared_meal(self):
        for supply in ("shared", "private"):
            sim, start = self.set_scene("visible", supply)
            request = {
                "velocity": torch.tensor([[[0.065, 0], [0.065, 0]]]),
                "effort": torch.ones(1, 2),
            }
            output = sim.habitat(start, {h.GROUP: request}, RandomStream(41, "cpu"))
            event = output.groups[h.GROUP].events
            self.assertEqual(event["meals"].tolist(), [[int(supply == "private"), 1]])
            self.assertEqual(event["missed"].tolist(), [[int(supply == "shared"), 0]])
            self.assertFalse(output.fields["available"].any())

    @torch.inference_mode()
    def test_private_transparent_trials_reduce_to_independent_worlds(self):
        sim = audit.setting(model(), SCENE, h.LAW, "private.transparent.intact")
        start = sim.start(3, seed=SEED)
        pop = start.groups[h.GROUP]
        # Restrict the roster after initial placement. All slots keep their
        # original action draws and their copies of the same resource paths.
        group = []
        state = start
        for _ in range(SCENE.steps):
            step = sim(state)
            group.append(step.records[h.GROUP])
            state = step.state
        for i in range(audit.SIZE):
            live = (torch.arange(audit.SIZE) == i).expand_as(pop.uid)
            single = replace(
                pop,
                uid=select(live, pop.uid, -1),
                body=masked(pop.body, live),
                memory=masked(pop.memory, live),
            )
            state = replace(start, groups={h.GROUP: single})
            for original in group:
                step = sim(state)
                state = step.state
                one = step.records[h.GROUP]
                for a, z in (
                    (one.observations, original.observations),
                    (one.actions, original.actions),
                    (one.events, original.events),
                    (one.signals, original.signals),
                ):
                    for k in a:
                        self.assertTrue(a[k][:, i].equal(z[k][:, i]), (i, k))


class PairedAudit(unittest.TestCase):
    def simulation(self, device="cpu"):
        layout = Layout(4, 1, torch.device(device))
        brain = model().to(device)
        data = audit.sample(brain, SCENE, h.LAW, layout, SEED, 0)
        self.assertEqual(brain.intervention, "intact")
        return data

    def verify(self, raw):
        return audit.inspect(raw, "buffered", SCENE, h.LAW, 4, SEED, 0)

    def test_reconstruct_reserves_and_shared_supply_without_the_controller(self):
        raw = self.simulation()
        row = self.verify(raw)
        self.assertEqual(row["private.visible.intact.missed"], 0)
        self.assertEqual(
            row["interaction.decisions"],
            row["shared.visible-transparent.decisions"]
            - row["private.visible-transparent.decisions"],
        )
        for arm in audit.ARMS:
            self.assertEqual(
                sum(
                    row[f"{arm}.{k}"]
                    for k in ("survived", "injured", "starved", "both")
                ),
                4,
            )
        arm = "shared.visible.intact"
        bad = deepcopy(raw)
        bad["records"][arm]["hits"].pop()
        with self.assertRaises(ValueError):
            self.verify(bad)
        bad = deepcopy(raw)
        item = bad["records"][arm]
        raw_values = audit.decode(
            item["trace"], torch.Size((SCENE.steps, 4, audit.SIZE, len(audit.COLUMNS)))
        )
        raw_values[0, 0, 0, 4] += 1
        item["trace"] = audit.encode(raw_values)
        with self.assertRaises(ValueError):
            self.verify(bad)
        for field in ("active", "positive"):
            bad = deepcopy(raw)
            data = bad["initial"]
            item = audit.decode(data[field], torch.Size((4, h.SCENE.surfaces)))
            data[field] = audit.encode(1 - item)
            with self.assertRaises(ValueError):
                self.verify(bad)
        bad = deepcopy(raw)
        bad["records"][arm]["remaining"] = audit.encode(
            torch.zeros(4, audit.SIZE, h.SCENE.surfaces)
        )
        with self.assertRaises(ValueError):
            self.verify(bad)

    def test_portable_archive_checks_the_policy_and_interventions(self):
        with (
            TemporaryDirectory() as directory,
            patch.object(risk, "read", return_value=model()),
        ):
            root = Path(directory)
            seed = risk.SEEDS[0]
            path = root / f"buffered-{seed}.json.gz"
            save(path, {"seed": seed})
            opts = {
                "out": root / "archive",
                "seed": seed,
                "mode": "buffered",
                "policies": root,
                "scene": SCENE,
                "design": study.Design(3, 1, 4000),
            }
            row = study.trial(**opts)
            self.assertEqual(row, study.trial(**opts, audit=True))
            self.assertEqual(row, study.trial(**opts, reproduce=True))
            save(path, {"seed": seed + 1})
            with self.assertRaises(ValueError):
                study.trial(**opts, audit=True)

    @unittest.skipUnless(torch.cuda.is_available(), "Moving competition on CUDA")
    def test_gpu_population_can_be_audited_on_cpu(self):
        records = self.simulation("cuda")
        self.verify(records)
        self.assertEqual(self.simulation("cuda"), records)
