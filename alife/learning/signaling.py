"""Train joint or individual control through actions in a diffusing field."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

from alife.core import Decision, Layout, RandomStream, select
from alife.habitats.signaling import act, arrange, consume, measurements
from alife.spatial.transport import concentrations

from .optimization import TrajectoryOptimizer
from .returns import actor_critic


@dataclass(frozen=True)
class Schedule:
    first: Tensor
    offers: Tensor
    effect: Tensor

    @property
    def layout(self):
        return Layout(*self.first.shape, self.first.device, self.first.dtype)

    def copy_(self, other):
        for k, v in vars(self).items():
            v.copy_(getattr(other, k))

    def to(self, device):
        return Schedule(**{k: v.to(device) for k, v in vars(self).items()})


def batch(cfg, layout, seed, index):
    rng = RandomStream(seed, layout.device, "trace", str(index))
    schedule = Schedule(**arrange(cfg, layout, rng.fork("environment")))
    draws = rng.fork("policy").uniform(cfg.steps, *layout.shape, 2, dtype=layout.dtype)
    return schedule, draws


def combine(decision, other, first):
    """Apply the first policy at the exposed body, the other at its neighbor.

    Model assignment is an intervention. Both models have the same input fields.
    """

    def fuse(x, y):
        return {k: select(first, v, y[k]) for k, v in x.items()}

    return Decision(
        fuse(decision.actions, other.actions),
        fuse(decision.memory, other.memory),
        fuse(decision.signals, other.signals),
    )


@dataclass(frozen=True)
class Trial:
    decisions: dict
    events: dict
    measurements: dict
    signals: dict
    state: dict
    body: dict


class ClearingCourse:
    """Collapse the linear field to its exact fixed-site response per emission."""

    def __init__(self, cfg, device):
        self.cfg = cfg
        kernel = cfg.kernel(device)
        identity = torch.eye(2, device=device)
        self.internal = kernel * identity
        self.external = kernel * (1 - identity)

    def run(
        self,
        model,
        plan,
        draws,
        *,
        partner=None,
        inherited=None,
        emit=None,
        isolated=None,
        sense_own=True,
        donors=None,
        donor_mask=None,
        receive_external=None,
        block_regulation=False,
        block_working=False,
        diagnostics=False,
    ):
        cfg = self.cfg
        layout = plan.layout
        if inherited is not None and (
            partner is not None
            or draws is not None
            or block_regulation
            or block_working
        ):
            raise ValueError(
                "Inherited individuals supply their own deterministic policies"
            )
        private = model.initial(layout, {} if inherited is None else inherited)
        body = {
            "feedback": layout.zeros(2),
            "last_touch": layout.zeros(),
            "balance": layout.zeros(),
        }
        quiet = cfg.isolated if isolated is None else isolated
        if donors is not None and (
            quiet or donors.shape != (cfg.steps, *layout.shape, 2)
        ):
            raise ValueError("External replay requires a matching coupled history")
        if donor_mask is not None and (
            donors is None
            or donor_mask.shape != donors.shape[:-1]
            or donor_mask.device != layout.device
            or donor_mask.dtype != torch.bool
        ):
            raise ValueError("Replay requires a source mask by tick, world and body")
        if receive_external is not None and (
            receive_external.shape != layout.shape
            or receive_external.device != layout.device
            or receive_external.dtype != torch.bool
        ):
            raise ValueError("Supply one external receptor switch per body")
        genes = {} if emit is None else {"emit": emit}
        first = plan.first != 0
        actions, events, inputs, signals = [], [], [], []
        empty = layout.zeros(2)
        blank = layout.zeros()
        for t in range(cfg.steps):
            if t:
                past = torch.stack([e["release"] for e in events])
                scent = concentrations(self.internal, past) if sense_own else empty
                if not quiet:
                    supplied = past if donors is None else donors[:t]
                    if donor_mask is not None:
                        # Intervene on selected outgoing deposits only. The
                        # other body's newer actions continue to change the field.
                        supplied = torch.where(
                            donor_mask[:t, ..., None], supplied, past
                        )
                    outside = concentrations(self.external, supplied)
                    if receive_external is not None:
                        outside = outside * receive_external.unsqueeze(-1)
                    scent = scent + outside
            else:
                scent = empty
            sites = plan.offers if t == cfg.decision else empty
            center = plan.first if t == 0 else blank
            obs = measurements(cfg, body, sites, scent, center)
            draw = None if draws is None else draws[t]
            choice = (
                model(obs, private, inherited, None)
                if inherited is not None
                else model.step(
                    obs,
                    private,
                    draw,
                    block_regulation=block_regulation,
                    block_working=block_working,
                )
            )
            if partner is not None:
                other = partner.step(
                    obs,
                    private,
                    draw,
                    block_regulation=block_regulation,
                    block_working=block_working,
                )
                choice = combine(choice, other, first)
            private = choice.memory
            intent = act(body, choice.actions, genes)
            sample = sites.gather(-1, intent["port"].unsqueeze(-1)).squeeze(-1)
            body, event = consume(cfg, body, center + sample, plan.effect, intent)
            actions.append(choice.actions)
            events.append(event)
            if diagnostics:
                inputs.append(obs)
            signals.append(choice.signals)

        def stack(items):
            return (
                {k: torch.stack([x[k] for x in items]) for k in items[0]}
                if items
                else {}
            )

        return Trial(
            stack(actions), stack(events), stack(inputs), stack(signals), private, body
        )


def objective(trial, plan, *, share, entropy, reconstruct):
    """No emission target, partner feedback or gradient through the tracer."""
    s, e = trial.signals, trial.events
    gain, harm = e["touch"][-1].unbind(-1)
    # The initial compulsory contact is exogenous. Only the final intake
    # and the cost of each emission enter training.
    personal = torch.cat(
        (-e["cost"][:-1], (gain - harm - e["cost"][-1]).unsqueeze(0)), 0
    )
    rewards = personal + share * personal.flip(-1)

    def combined(key):
        # Earlier arm requests have no material to act on.
        return s["emit_" + key] + torch.cat(
            [torch.zeros_like(s["port_" + key][:-1]), s["port_" + key][-1:]], 0
        )

    loss, stats = actor_critic(
        combined("logp"),
        s["value"],
        rewards,
        combined("entropy"),
        gamma=0.98,
        trace=1.0,
        entropy_weight=entropy,
    )
    loss = loss + reconstruct * s["reconstruction"].mean()
    exposed = (plan.first != 0).to(gain.dtype)
    stats.update(
        {
            "exposed": (gain * exposed).sum(-1).mean(),
            "neighbor": (gain * (1 - exposed)).sum(-1).mean(),
            "releases": e["release"].sum((0, 3)).mean(),
            "return": personal.sum(0).mean(),
        }
    )
    return loss, stats


class TraceTrainer(TrajectoryOptimizer):
    def __init__(self, brain, fit, course, *, share, graph=False):
        super().__init__(brain, fit, graph=graph)
        self.course = course
        self.share = share

    def backward(self, schedule, draws):
        trial = self.course.run(self.brain, schedule, draws)
        loss, stats = objective(
            trial,
            schedule,
            share=self.share,
            entropy=self.config.entropy,
            reconstruct=self.config.reconstruct,
        )
        loss.backward()
        return stats
