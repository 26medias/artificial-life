"""Sequential access to renewing stores observed through rearranged local ports."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from alife.core import (
    Engine,
    Founders,
    Habitat,
    Initial,
    Organism,
    Outcome,
    Resolution,
    Sensor,
)
from alife.habitats.sampling import Sampler, benefit

RESIDENT = "resident"
VISITOR = "visitor"
ORDER = (RESIDENT, VISITOR)


@dataclass(frozen=True)
class Patch:
    sites: int = 4
    bands: int = 6
    access: int = 8
    meals: int = 4
    wait: int = 0
    renewal: float = 0.4
    portion: float = 0.25
    noise: float = 0.05

    def __post_init__(self):
        if (
            self.sites < 2
            or self.sites % 2
            or min(self.bands, self.access, self.meals) < 1
            or self.wait < 0
            or not 0 < self.portion <= self.renewal <= 1
            or not math.isfinite(self.noise)
            or self.noise < 0
        ):
            raise ValueError(
                "Supply balanced sites, viable renewal and finite durations"
            )

    @property
    def opening(self):
        return self.access + 1 + self.wait

    @property
    def steps(self):
        return self.opening + self.meals

    def active(self, tick):
        if not 0 <= tick < self.steps:
            raise ValueError("No more sampled frames in this trial")
        if tick < self.access:
            return RESIDENT
        return VISITOR if tick >= self.opening else None


def arrange(cfg, layout, rng, *, signature=None):
    """The fields contain both physical variables and latent consequences."""
    if layout.slots != 1:
        raise ValueError("Use one slot in each population")
    w = layout.worlds
    n = cfg.sites

    def uniform(key, *dims):
        return rng.fork(key).uniform(*dims, dtype=layout.dtype)

    if signature is None:
        signature = 2 * uniform("appearance", w, n, cfg.bands) - 1
    if (
        signature.shape != (w, n, cfg.bands)
        or signature.dtype != layout.dtype
        or signature.device != torch.empty(0, device=layout.device).device
    ):
        raise ValueError("Provide one compatible material array per world")
    rich = uniform("consequence", w, 1, n).argsort(-1) < n // 2
    # Each individual has its own receiver ordering and noise. A port is
    # meaningful only on the current tick.
    order = uniform("ports", w, cfg.steps, 2, n).argsort(-1)
    noisy = (
        signature[:, None, None]
        .expand(w, cfg.steps, 2, n, cfg.bands)
        .gather(-2, order[..., None].expand(-1, -1, -1, -1, cfg.bands))
    )
    noisy = noisy + cfg.noise * rng.fork("noise").normal(
        *noisy.shape, dtype=layout.dtype
    )
    return {"rich": rich, "order": order, "image": noisy, "stock": layout.full(1.0, n)}


def ports(fields, tick, group):
    i = ORDER.index(group)
    return fields["order"][:, tick, i : i + 1]


def observe(cfg, fields, tick, group, feedback, *, visibility="full", amount=None):
    """Alter only the amount channel in the sensory control conditions."""
    if visibility not in ("full", "blank", "last", "early"):
        raise ValueError("Unrecognized supply receptor")
    i = ORDER.index(group)
    x = fields["image"][:, tick, i : i + 1]
    if amount is None:
        amount = group == VISITOR
    if amount:
        stock = fields["stock"].gather(-1, ports(fields, tick, group))
        if tick < cfg.opening and (
            visibility == "blank"
            or (visibility == "last" and tick != cfg.access)
            or (visibility == "early" and tick == cfg.access)
        ):
            stock = torch.ones_like(stock)
        x = torch.cat((x, stock.unsqueeze(-1)), -1)
    return {"sites": x, "feedback": feedback}


def take(cfg, fields, tick, choice, *, reverse=False, neutral=False):
    """Resolve one intake. The same volume leaves either kind of site."""
    group = cfg.active(tick)
    stock = fields["stock"]
    available = stock + cfg.renewal * (1 - stock)
    if group is None:
        return torch.ones_like(stock), stock.new_zeros(*stock.shape[:2], 2)
    index = ports(fields, tick, group).gather(-1, choice.unsqueeze(-1))
    if neutral:
        feedback = stock.new_zeros(*stock.shape[:2], 2)
    else:
        helps = fields["rich"].gather(-1, index)
        if reverse and group == RESIDENT:
            helps = ~helps
        feedback = torch.cat([helps, ~helps], -1).to(stock.dtype)
    # For 0 < portion <= renewal every request is fully funded, including
    # repeated withdrawals from the same site.
    updated = available.scatter_add(
        -1, index, stock.new_full(index.shape, -cfg.portion)
    )
    return updated, feedback


class Receptors(Sensor):
    def __init__(self, cfg, visibility, *, amount=None):
        super().__init__()
        self.cfg = cfg
        self.visibility = visibility
        self.amount = amount

    def forward(self, state, group, rng):
        return observe(
            self.cfg,
            state.fields,
            state.tick,
            group,
            state.groups[group].body["feedback"],
            visibility=self.visibility,
            amount=self.amount,
        )


class Stores(Habitat):
    def __init__(self, cfg, *, reverse=False, neutral=False):
        super().__init__()
        self.cfg = cfg
        self.reverse = reverse
        self.neutral = neutral

    def start(self, layouts, rng):
        if set(layouts) != set(ORDER) or any(v.slots != 1 for v in layouts.values()):
            raise ValueError("Use two populations with one occupied slot each")
        fields = arrange(self.cfg, layouts[RESIDENT], rng)
        return Initial(fields, {k: Founders(v.founders()) for k, v in layouts.items()})

    def forward(self, state, intents, rng):
        active = self.cfg.active(state.tick)
        choice = None if active is None else intents[active]["sample"]
        stock, signal = take(
            self.cfg,
            state.fields,
            state.tick,
            choice,
            reverse=self.reverse,
            neutral=self.neutral,
        )
        output = {}
        for key, group in state.groups.items():
            effect = signal if key == active else torch.zeros_like(signal)
            net = benefit(effect)
            body = {"feedback": effect, "balance": group.body["balance"] + net}
            output[key] = Outcome(
                body,
                group.alive,
                events={
                    "net": net,
                    "intake": torch.full_like(
                        net, self.cfg.portion if key == active else 0.0
                    ),
                },
            )
        return Resolution({**state.fields, "stock": stock}, output)


def arena(
    resident, visitor, cfg=Patch(), *, visibility="full", reverse=False, debug=False
):
    return Engine(
        Stores(cfg, reverse=reverse),
        {
            RESIDENT: Organism(1, Receptors(cfg, "full"), resident, Sampler()),
            VISITOR: Organism(1, Receptors(cfg, visibility), visitor, Sampler()),
        },
        debug=debug,
    )
