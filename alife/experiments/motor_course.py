"""Roll out the metabolic learning experiment in isolated, well-funded bodies."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from alife.core import Channels, Layout, RandomStream
from alife.experiments.motor_learning import GROUP, build
from alife.learning.optimization import TrajectoryOptimizer
from alife.learning.returns import actor_critic


@dataclass(frozen=True)
class Life:
    position: torch.Tensor
    energy: torch.Tensor
    mount: torch.Tensor
    stock: torch.Tensor
    ceiling: torch.Tensor
    turns: torch.Tensor

    @property
    def layout(self):
        return Layout(*self.energy.shape, self.energy.device, self.energy.dtype)

    def copy_(self, other):
        for key, v in vars(self).items():
            v.copy_(getattr(other, key))


@dataclass(frozen=True)
class History:
    net: torch.Tensor
    motor: torch.Tensor
    signals: Channels
    memory: Channels
    position: torch.Tensor
    stock: torch.Tensor
    energy: torch.Tensor


def changes(rng, layout, steps, *, period=96):
    """Unannounced turns before a decision, never at birth.

    Equal prior probabilities of stable, once at a random time in the middle
    half of a life, or independent half-turns with hazard 1 / period.
    """
    if steps < 4 or period < 1:
        raise ValueError("Use at least four ticks and a positive expected period")
    shape = layout.shape
    regime = rng.fork("regime").uniform(*shape)
    time = steps // 4 + (rng.fork("single").uniform(*shape) * (steps // 2)).long()
    draw = rng.fork("frequent").uniform(steps, *shape)
    t = torch.arange(steps, device=layout.device)[:, None, None]
    once = (regime >= 1 / 3) & (regime < 2 / 3) & (t == time)
    many = (regime >= 2 / 3) & (t > 0) & (draw < 1 / period)
    return (once | many).long() * 4


class Isolated:
    """One body, no contacts, births, deaths or energy clipping during training.

    The grid, receptors, metabolism and motor use the simulator's components.
    Only the sensory frame and the body's change of reserve enter the learner.
    """

    def __init__(self, cfg, device):
        self.engine = build(cfg).to(device)
        self.cfg = cfg
        self.eye = self.engine.groups[GROUP].sensor
        self.body = self.engine.groups[GROUP].body
        self.env = self.engine.habitat

    @torch.no_grad()
    def batch(self, worlds, steps, seed, index):
        cfg = self.cfg
        if (
            steps >= cfg.lifespan
            or steps * (cfg.basal + cfg.work) >= cfg.initial
            or cfg.initial + steps * max(0.0, cfg.aperture - cfg.basal) >= cfg.limit
        ):
            raise ValueError("Use a fully funded life away from death and saturation")
        start = self.engine.start(worlds, seed=seed * 1_000_000 + index)
        body = start.groups[GROUP].body
        layout = self.engine.layouts(worlds)[GROUP]
        rng = RandomStream(seed, layout.device, "motor", str(index))
        tape = Life(
            body["position"],
            body["energy"],
            body["mount"],
            start.fields["stock"],
            start.fields["ceiling"],
            changes(rng, layout, steps),
        )
        draws = rng.fork("action").uniform(steps, *layout.shape, dtype=layout.dtype)
        return tape, draws

    @torch.no_grad()
    def advance(self, position, stock, ceiling, energy, mount, action):
        # The intake body has zero inertia and no fatigue-limited thrust.
        body = {
            "energy": energy,
            "mount": mount,
            "fatigue": torch.zeros_like(energy),
            "recovery": torch.zeros_like(mount),
            "velocity": torch.zeros_like(position),
            "trace": position.new_zeros(*energy.shape, self.env.cfg.chemicals),
        }
        intent = self.body(body, action, {}, None)
        position = self.env.cfg.box.move(position, intent["velocity"])[0]
        full = self.env.replenish({"stock": stock, "ceiling": ceiling})
        stock, amount = self.env.grid.share(full, position, intent["demand"][..., None])
        net = amount.squeeze(-1) - intent["cost"]
        # Keep the production settlement order for exact comparison.
        energy = (energy - intent["cost"]) + amount.squeeze(-1)
        return position, stock, energy, net

    def run(
        self,
        brain,
        life,
        draws,
        *,
        override=None,
        window=None,
        block=None,
        training=False,
    ):
        if draws.shape != life.turns.shape or draws.shape[1:] != life.layout.shape:
            raise ValueError("Supply one draw per decision")
        if override is not None and override.shape != draws.shape:
            raise ValueError("Intervention must match the decision tape")
        if window is not None and (
            override is None or not 0 <= window[0] < window[1] <= len(draws)
        ):
            raise ValueError("Windowed replay requires a tape and a valid time range")
        lo, hi = (0, len(draws)) if window is None else window
        position, stock, energy, mount = (
            life.position,
            life.stock,
            life.energy,
            life.mount,
        )
        memory = brain.initial(life.layout, {})
        net, actions, reports = [], [], []
        for i in range(len(draws)):
            mount = (mount + life.turns[i]) % 8
            points = position.unsqueeze(-2) + self.eye.offsets
            local = self.env.grid.sample(stock, points)
            response = brain.step(
                {"local": local, "energy": energy},
                memory,
                draws[i],
                override=override[i] if override is not None and lo <= i < hi else None,
                block=block,
                training=training,
            )
            memory = response.memory
            position, stock, energy, change = self.advance(
                position, stock, life.ceiling, energy, mount, response.actions
            )
            net.append(change)
            actions.append(response.actions["motor"])
            reports.append(response.signals)
        signals = {k: torch.stack([r[k] for r in reports]) for k in reports[0]}
        return History(
            torch.stack(net),
            torch.stack(actions),
            signals,
            memory,
            position,
            stock,
            energy,
        )


class RetentionTrainer(TrajectoryOptimizer):
    """Optimize the shared neural regulator across lives through sampled actions."""

    def __init__(self, brain, config, course, *, graph=False):
        super().__init__(brain, config, graph=graph)
        self.course = course

    def backward(self, schedule, draws):
        result = self.course.run(self.brain, schedule, draws, training=True)
        s = result.signals
        loss, stats = actor_critic(
            s["log_prob"],
            s["baseline"],
            result.net / self.brain.scale,
            s["entropy"],
            gamma=0.98,
            trace=0.93,
            entropy_weight=0,
        )
        error = s["reconstruction"].mean()
        objective = loss + self.config.reconstruct * error
        objective.backward()
        stats.update(
            net=result.net.mean(),
            late=result.net[-len(result.net) // 4 :].mean(),
            retention=s["retention"].mean().detach(),
            spread=s["retention"].std().detach(),
            reconstruction=error.detach(),
        )
        return stats
