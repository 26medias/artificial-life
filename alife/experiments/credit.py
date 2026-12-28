"""Separate private reinforcement of simultaneous commands in a shared world."""

from __future__ import annotations

from dataclasses import replace

import torch
from torch import nn

from alife.core import Decision
from alife.experiments.exchange_learning import GROUP, Ecology, JointLearner, build
from alife.habitats.basin import Membrane
from alife.neural.plasticity import SynapticGain

DEFAULT_FIELD = Ecology()
KINDS = ("leaky", "direct", "tied")
BLOCKS = ("outside", "change", "prediction", "commands", "uniform", "all")


class Mounted(Membrane):
    """Two private actuator connections fixed during development."""

    def develop(self, layout, placement, genes, rng):
        b = super().develop(layout, placement, genes, rng)
        b["mount"] = (8 * rng.fork("individual").uniform(*layout.shape)).long()
        b["polarity"] = torch.where(
            rng.fork("polarity").uniform(*layout.shape) < 0.5, -1.0, 1.0
        )
        return b

    def forward(self, body, actions, genes, rng):
        motor = actions["motor"]
        physical = {
            **actions,
            "motor": torch.where(motor == 0, 0, (motor - 1 + body["mount"]) % 8 + 1),
            "pump": actions["pump"] * body["polarity"],
        }
        return super().forward(body, physical, genes, rng)


class Adaptive(JointLearner):
    """Perception supplies both an action basis and a plasticity regulator.

    The basis and private critic match the joint learner. A local sensory
    pathway sees all scaled sites, the two central samples, reserve change,
    previous prediction and whether each actuator was used. It cannot
    identify the hidden motor angle, pump polarity, transfers or payers.
    """

    width = 6
    pools = 4
    latent = 5
    scale = 0.05

    def __init__(self, kind="leaky", *, stochastic=False, budgeted=False):
        super().__init__()
        if kind not in KINDS:
            raise ValueError("Unknown plasticity regulator")
        self.kind = kind
        self.stochastic = stochastic
        self.budgeted = budgeted
        self.draws = (1 if budgeted else 2) if stochastic else 0
        self.gate = SynapticGain(
            self.channels,
            self.width,
            2,
            latent=self.latent,
            signals=self.pools,
            direct=kind == "direct",
            tied=kind == "tied",
            budgeted=budgeted,
        )
        self.baseline = nn.Sequential(
            nn.Linear(self.width + self.latent + self.pools, 16),
            nn.Tanh(),
            nn.Linear(16, 1),
        )

    def initial(self, layout, genes):
        return {
            **super().initial(layout, genes),
            **self.gate.initial(layout),
            "used": layout.zeros(2),
        }

    def regulate(self, local, center, feedback, memory, *, training, block):
        context = torch.cat(
            (
                center,
                feedback[..., None].clamp(-3, 3),
                memory["prediction"][..., None],
                memory["used"],
            ),
            -1,
        )
        if block is not None:
            if block not in BLOCKS:
                raise ValueError("Unknown intervention")
            if block in ("all", "outside"):
                local = torch.zeros_like(local)
            if block != "uniform":
                span = {
                    "outside": slice(0, 2),
                    "change": slice(2, 3),
                    "prediction": slice(3, 4),
                    "commands": slice(4, 6),
                    "all": slice(None),
                }[block]
                context[..., span] = 0
        return self.gate(
            local, context, memory, reconstruct=training, uniform=block == "uniform"
        )

    def step(
        self,
        obs,
        memory,
        draws,
        *,
        training=False,
        block=None,
        override=None,
        override_mask=None,
        release=None,
    ):
        reserve = obs["energy"]
        (choices, features), local, center = self.inputs(obs)
        feedback = torch.where(
            memory["experienced"], (reserve - memory["previous"]) / self.scale, 0.0
        )
        gain, internal, signals = self.regulate(
            local, center, feedback, memory, training=training, block=block
        )
        if self.stochastic:
            if release is None:
                raise ValueError("All-or-none updates need separate gain draws")
            gain, signals["log_prob"], signals["entropy"] = self.gate.sample(
                gain, release
            )
        elif release is not None:
            raise ValueError("Unexpected gain draws for a continuous regulator")
        if override is not None:
            if training or override.shape != gain.shape:
                raise ValueError("Supply paired gains in evaluation only")
            forced = override.clamp(0, self.gate.limit)
            if override_mask is not None:
                if (
                    override_mask.shape != reserve.shape
                    or override_mask.dtype != torch.bool
                ):
                    raise ValueError("A gain intervention needs one boolean per body")
                gain = torch.where(override_mask[..., None], forced, gain)
            else:
                gain = forced
        elif override_mask is not None:
            raise ValueError("A mask requires replacement gains")
        signals["gain"] = gain
        acts, learned, policy = self.policy(
            memory,
            choices,
            features,
            feedback,
            draws,
            actor_gain=self.policy.expand_gains(gain),
        )
        used = torch.stack((acts["motor"].ne(0), acts["pump"].ne(0)), -1).to(
            reserve.dtype
        )
        new = {**learned, **internal, "previous": reserve, "used": used}
        if training:
            x = torch.cat((signals["embedding"], signals["pool"]), -1).detach()
            signals["baseline"] = self.baseline(x).squeeze(-1)
        if training and not self.stochastic:
            logps, entropy = [], []
            for key, command in acts.items():
                p = policy[key + "_probability"]
                log = p.clamp_min(1e-12).log()
                logps.append(log.gather(-1, command[..., None]).squeeze(-1))
                entropy.append(-(p * log).sum(-1))
            signals["log_prob"] = sum(logps)
            signals["entropy"] = sum(entropy)
        actions = {
            "motor": acts["motor"],
            "pump": self.sign[acts["pump"]],
            "open": torch.ones_like(reserve),
        }
        return Decision(actions, new, {**policy, **signals})

    def forward(self, obs, memory, genes, rng):
        energy = obs["energy"]
        draws = {
            k: rng.fork(k).uniform(*energy.shape, dtype=energy.dtype)
            for k in self.policy.widths
        }
        release = (
            rng.fork("release").uniform(
                *energy.shape, *(() if self.budgeted else (2,)), dtype=energy.dtype
            )
            if self.stochastic
            else None
        )
        return self.step(obs, memory, draws, release=release)


def experiment(brain, *, cfg=DEFAULT_FIELD, slots=6, inertia=0.0, debug=False):
    sim = build(slots=slots, cfg=cfg, debug=debug)
    specimen = sim.groups[GROUP]
    specimen.controller = brain
    specimen.body = Mounted(
        sim.habitat.cfg,
        replace(cfg.body(), inertia=inertia),
        material=[1.0],
        trace=[cfg.trail],
    )
    return sim
