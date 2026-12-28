"""Account for contact coverage, timing and the contents of visual event records."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import torch
import torch.nn.functional as F

from alife.analysis.estimates import paired_curves
from alife.core import RandomStream
from alife.experiments import daylight_probe as p
from alife.experiments.archive import load, save
from alife.habitats.commons import contest

d = p.d
QUERIES = ("own", "query")
STORES = ("scene", "skin", "encountered", "catalog")
SPLITS = ("all", "seen", "new")


class History:
    """An external reconstruction of what each current individual has touched."""

    def __init__(self, model, pop):
        self.model = model
        layout = pop.layout(pop.body["position"].dtype)
        self.scene = model.store.initial(layout)
        self.skin = model.store.initial(layout)
        self.seen = layout.zeros(p.CFG.materials, dtype=torch.bool)
        self.contacts = layout.zeros(dtype=torch.long)
        self.writes = layout.zeros(dtype=torch.long)
        self.invalid = torch.zeros((), device=layout.device, dtype=torch.bool)

    def record(self, state, result):
        old = state.groups[d.GROUP]
        new = result.state.groups[d.GROUP]
        record = result.records[d.GROUP]
        fields = state.fields
        # Reconstruct the physical winners with the identical tie-breaking stream.
        rng = RandomStream(
            state.seed, state.device, "step", str(state.tick), "habitat", "contest"
        )
        winners, _ = contest(
            p.CFG.box,
            fields,
            old.body["position"],
            record.intents["velocity"],
            old.body["radius"],
            old.alive,
            rng,
        )
        catalog = fields["spectra"]
        identity = (fields["contact_spectrum"][:, :, None] == catalog[:, None]).all(-1)
        mapped = winners.float() @ identity.float()
        signs = fields["effects"]
        expected = mapped @ torch.stack((signs, ~signs), -1).float()
        self.invalid |= (identity.sum(-1) != 1).any() | (
            expected != record.events["touch"]
        ).any()
        active = new.alive & (new.uid == old.uid)
        self.seen = (self.seen | (mapped > 0)) & active[..., None]
        feedback = new.body["feedback"]
        touched = feedback.sum(-1) > 0
        write = touched & new.memory["measured"]
        self.contacts = active * (self.contacts + touched.long())
        self.writes = active * (self.writes + write.long())
        effect = (feedback[..., 0] - feedback[..., 1]).clamp(-1, 1).unsqueeze(-1)
        for store, key in (
            (self.scene, new.memory["prior_key"]),
            (
                self.skin,
                F.pad(
                    F.normalize(new.body["last_touch"], dim=-1, eps=1e-6),
                    (0, self.model.link.source),
                ),
            ),
        ):
            values = self.model.store.write(store, key, effect, write)
            for k, v in values.items():
                store[k] = v * active.reshape(*active.shape, *([1] * (v.ndim - 2)))

    def records(self, pop, textures, sign):
        f = pop.body["feedback"]
        # Finish the pending write with no change to the actual population.
        expected = self.model.store.write(
            pop.memory,
            pop.memory["prior_key"],
            (f[..., 0] - f[..., 1]).clamp(-1, 1).unsqueeze(-1),
            pop.memory["measured"] & (f.sum(-1) > 0),
        )
        if self.invalid or any(
            not torch.equal(v, self.scene[k]) for k, v in expected.items()
        ):
            raise ValueError("Contact reconstruction or event timing changed")
        complete = p.ideal_records(self.model, pop, textures, sign)
        known = complete["occupied"].clone()
        known[..., : textures.shape[1]] &= self.seen.flip(-1)
        return (self.scene, self.skin, {**complete, "occupied": known}, complete)


@torch.inference_mode()
def measure(models, seed, worlds):
    model = models["learn"]
    engine = d.build(models, p.TRIAL).to(model.motors.device)
    state = engine.start(worlds, seed=seed)
    h = History(model, state.groups[d.GROUP])
    for _ in range(d.LIGHT.day):
        result = engine(state)
        h.record(state, result)
        state = result.state
    pop = state.groups[d.GROUP]
    labels = state.fields["spectra"]
    signs = 2 * state.fields["effects"].float() - 1
    records = h.records(pop, labels, signs)
    answers = []
    for j in range(labels.shape[1]):
        texture = labels[:, j]
        frame = p.odor(texture, pop.body["wiring"])
        scores = []
        for arm, obs, memory, _ in p.alternatives(
            model, pop, frame, texture, records[-1]
        ):
            if arm not in QUERIES:
                continue
            query = model.addresses(obs, memory)[2]
            recalled = torch.stack(
                [model.store(query.unsqueeze(-2), r)[..., 0, 0] for r in records], -1
            )
            scores.append(0.5 * (1 + (recalled * signs[:, None, j, None]).sign()))
        answers.append(torch.stack(scores, -2))
    accuracy = torch.stack(answers, 2)
    active = pop.alive[..., None].expand_as(h.seen)
    split = torch.stack((active, h.seen, active & ~h.seen), -1)
    correct = (accuracy[..., None] * split[:, :, :, None, None, :]).sum(
        (1, 2), dtype=torch.float64
    )
    histogram = (
        F.one_hot(h.seen.sum(-1), labels.shape[1] + 1) * pop.alive[..., None]
    ).sum(1)
    return {
        "coverage": histogram.tolist(),
        "contacts": h.contacts.sum(1).tolist(),
        "writes": h.writes.sum(1).tolist(),
        "samples": split.sum((1, 2)).tolist(),
        "correct": correct.tolist(),
    }


def inspect(row, original):
    count = torch.tensor(original["living"], dtype=torch.float64)
    worlds = len(count)

    def data(k, shape, *, ties=False):
        x = torch.tensor(row[k], dtype=torch.float64)
        if (
            x.shape != (worlds, *shape)
            or (x < 0).any()
            or not x.isfinite().all()
            or not torch.equal(x * (2 if ties else 1), (x * (2 if ties else 1)).round())
        ):
            raise ValueError(
                "Expected nonnegative counts with half credit only for ties"
            )
        return x

    coverage = data("coverage", (5,))
    contacts = data("contacts", ())
    writes = data("writes", ())
    samples = data("samples", (3,))
    correct = data("correct", (2, 4, 3), ties=True)
    if (
        not torch.equal(coverage.sum(-1), count)
        or (writes > contacts).any()
        or (contacts > d.LIGHT.day * count).any()
        or not torch.equal(
            coverage @ torch.arange(5, dtype=torch.float64), samples[:, 1]
        )
        or not torch.equal(samples[:, 0], 4 * count)
        or not torch.equal(samples[:, 0], samples[:, 1:].sum(-1))
        or not torch.equal(correct[..., 0], correct[..., 1:].sum(-1))
        or (correct > samples[:, None, None]).any()
        or not samples.sum(0).gt(0).all()
    ):
        raise ValueError("Invalid contact coverage or recalled outcome counts")
    reference = torch.tensor(original["sums"], dtype=torch.float64)[
        ..., p.METRICS.index("accuracy")
    ]
    for i, names in enumerate((("own", "records"), ("query", "both"))):
        for j, name in zip((0, 3), names, strict=True):
            if not torch.equal(correct[:, i, j, 0], 4 * reference[p.ARMS.index(name)]):
                raise ValueError(
                    "The recorded histories did not reproduce the original probe"
                )
    result = {
        "mean_known": float(samples[:, 1].sum() / count.sum()),
        "mean_contact_ticks": float(contacts.sum() / count.sum()),
        "mean_writes": float(writes.sum() / count.sum()),
    }
    scores = correct.sum(0) / samples.sum(0)
    for i, query in enumerate(QUERIES):
        for j, store in enumerate(STORES):
            for k, part in enumerate(SPLITS):
                result[f"{query}.{store}.{part}"] = float(scores[i, j, k])
    return {"metrics": result, "coverage": coverage.sum(0).long().tolist()}


def summary(fits, *, repeats=32768):
    if set(fits) != set(d.SEEDS):
        raise ValueError("Expected the original set of actors")
    data = {
        k: torch.tensor(
            [[fits[s]["metrics"][k]] for s in d.SEEDS[1:]], dtype=torch.float64
        )
        for k in fits[d.SEEDS[0]]["metrics"]
    }
    for query in QUERIES:
        for before, after in zip(STORES, STORES[1:], strict=False):
            data[f"{query}.{after}-{before}"] = (
                data[f"{query}.{after}.all"] - data[f"{query}.{before}.all"]
            )
    return {
        "starts": list(d.SEEDS),
        "fits": {str(s): v for s, v in fits.items()},
        "intervals": paired_curves(data, seed=p.BOOT, repeats=repeats),
    }


def study(
    out, device="cpu", *, root=d.t.ROOT, source=Path("runs/daylight/probe"), audit=False
):
    fits = {}
    for seed in d.SEEDS:
        path = out / f"contacts-{seed}.json.gz"
        prev = source / f"probe-{seed}.json.gz"
        original = load(prev)
        meta = original["settings"]
        config = {
            "source": hashlib.sha256(prev.read_bytes()).hexdigest(),
            "queries": list(QUERIES),
            "records": list(STORES),
            "splits": list(SPLITS),
        }
        if audit:
            data = load(path)
            if data["settings"] != config:
                raise ValueError("Changed probe or archive")
        else:
            if meta["policy"] != d.settings(seed, root, p.TRIAL, d.DEFAULT)[
                "policy"
            ] or meta["world_seed"] != p.SEED + d.SEEDS.index(seed):
                raise ValueError("Changed motor or world seed")
            models = d.actors(d.t.n.read(root, seed, device=device))
            data = {
                "settings": config,
                "device": str(device),
                "torch": str(torch.__version__),
                "results": measure(models, meta["world_seed"], meta["worlds"]),
            }
        fits[seed] = inspect(data["results"], original["results"])
        if not audit:
            save(path, data)
        print(
            seed,
            fits[seed]["coverage"],
            *(round(fits[seed]["metrics"]["own." + k + ".all"], 5) for k in STORES),
            flush=True,
        )
    path = out / "summary.json"
    report = summary(fits)
    if audit:
        if load(path) != report:
            raise ValueError("Stored diagnostic estimates changed")
    else:
        save(path, report)
    return fits


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=d.t.ROOT)
    parser.add_argument("--source", type=Path, default=Path("runs/daylight/probe"))
    parser.add_argument("--out", type=Path, default=Path("runs/daylight/contacts"))
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--audit", action="store_true")
    torch.set_num_threads(2)
    study(**vars(parser.parse_args()))
