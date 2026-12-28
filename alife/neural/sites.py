"""One modular policy for bodies that address a variable set of local sites."""

from __future__ import annotations

from dataclasses import dataclass, replace

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from alife.core import Channels, Controller, Decision, Layout

from .encoding import AttentionPool
from .field_memory import FieldMemory, FieldSpec
from .memory import Associations, Episodes, PlasticMap
from .regulation import Regulator, reservoirs

INTERVENTIONS = frozenset(
    {
        "intact",
        "no_recall",
        "no_plasticity",
        "no_regulation",
        "no_working",
        "no_prediction",
        "reset",
    }
)


@dataclass(frozen=True)
class SiteSpec:
    """Widths are independent of the number of receptors or available actions."""

    features: int = 6
    feedback: int = 2
    encode: int = 12
    working: int = 20
    decoder: int = 24
    episodes: int = 5
    concentrations: int = 4
    regulatory: int = 12
    frames: int = 3
    period: int = 2
    modular: bool = True
    recall_scale: float = 8.0
    recall_recency: float = 0.65
    merge_threshold: float | None = None
    merge_rate: float = 1.0
    weighted: bool = False

    def __post_init__(self):
        if (
            min(self.features, self.feedback, self.encode, self.working, self.decoder)
            < 1
        ):
            raise ValueError("Neural widths must be positive")
        if self.weighted and (not self.modular or self.merge_threshold is None):
            raise ValueError("Strengths require an associative store")


def at_site(field: Tensor, index: Tensor) -> Tensor:
    """Read the selected site along the penultimate dimension."""
    return field.gather(
        -2, index[..., None, None].expand(*index.shape, 1, field.shape[-1])
    ).squeeze(-2)


def categorical(probabilities: Tensor, draw: Tensor) -> Tensor:
    """Inverse CDF, with the last interval absorbing floating point roundoff."""
    return (draw[..., None] >= probabilities[..., :-1].cumsum(-1)).sum(-1)


class SiteBrain(Controller):
    """A cue-binding bias without a prescribed preference or action strategy.

    The sensor supplies measurements [world, slot, site, feature] and the
    effect of the previous action [world, slot, channel]. Each site indexes
    one possible motor operation. No global reward enters step().
    """

    def __init__(self, spec: SiteSpec, *, greedy=False, intervention="intact"):
        super().__init__()
        self.spec = spec
        self.greedy = greedy
        self.intervention = intervention
        d, h, f = spec.encode, spec.working, spec.feedback
        c = spec.concentrations if spec.modular else 0
        self.encoder = nn.Sequential(nn.Linear(spec.features, d), nn.Tanh())
        self.attention = AttentionPool(d, h + c, d)
        self.cell = nn.GRUCell(2 * d + 2 * f + 1 + c, h)
        self.query = nn.Linear(h, d)
        if spec.modular:
            self.regulator = Regulator(
                2 * d + f,
                spec.regulatory,
                reservoirs(c),
                frames=spec.frames,
                period=spec.period,
            )
            options = {"scale": spec.recall_scale, "recency": spec.recall_recency}
            if spec.merge_threshold is None:
                self.episodes = Episodes(d, f, spec.episodes, **options)
            else:
                self.episodes = Associations(
                    d,
                    f,
                    spec.episodes,
                    match=spec.merge_threshold,
                    rate=spec.merge_rate,
                    weighted=spec.weighted,
                    **options,
                )
            self.plastic = PlasticMap(d, f, h + c)
        extra = (2 * f + 1 + c) if spec.modular else 0
        self.integrate = nn.Sequential(
            nn.Linear(2 * d + h + extra, spec.decoder),
            nn.Tanh(),
        )
        self.predict = nn.Linear(spec.decoder, f)
        self.policy = nn.Linear(spec.decoder, 1)
        self.value = nn.Linear(h + spec.decoder, 1)

    def initial(self, layout, genes):
        spec = self.spec
        state = {
            "hidden": layout.zeros(spec.working),
            "chosen": layout.zeros(spec.encode),
            "forecast": layout.zeros(spec.feedback),
            "experienced": layout.zeros(dtype=torch.bool),
        }
        if spec.modular:
            state.update(self.regulator.initial(layout))
            state.update(self.episodes.initial(layout))
            state["weights"] = self.plastic.initial(layout)
        return state

    def step(
        self,
        observations: Channels,
        memory: Channels,
        genes: Channels,
        *,
        draw: Tensor | None = None,
        intervention="intact",
        forced: Tensor | None = None,
    ) -> Decision:
        """One differentiable policy step. Without a draw, choose the mode."""
        if intervention not in INTERVENTIONS:
            raise ValueError(f"Unknown intervention {intervention!r}")
        x, feedback = observations["sites"], observations["feedback"]
        if x.shape[-2] < 1:
            raise ValueError("At least one site is required")
        if intervention == "reset":
            memory = self.initial(
                Layout(*x.shape[:2], device=x.device, dtype=x.dtype), genes
            )
        valid = memory["experienced"]
        effect = feedback * valid[..., None]
        h = memory["hidden"]
        if intervention == "no_working":
            h = torch.zeros_like(h)
        previous = memory["chosen"]
        error = effect - memory["forecast"]
        if intervention == "no_prediction":
            error = torch.zeros_like(error)
        local = self.encoder(x)
        query = h
        if self.spec.modular:
            query = torch.cat([h, memory["pool"]], -1)
        summary, attention = self.attention(local, query)
        cell_in = [summary, previous, effect, error, valid[..., None].to(x.dtype)]
        extra, state, signals = [], {}, {"attention": attention}
        if self.spec.modular:
            frame = torch.cat([summary, previous, effect], -1)
            reg = self.regulator(frame, memory)
            if intervention == "no_regulation":
                reg["pool"] = torch.zeros_like(reg["pool"])
                reg["drive"] = torch.zeros_like(reg["drive"])
            cell_in.append(reg["pool"])
            state.update(reg)
            signals.update(
                {
                    "levels": reg["pool"],
                    "secretion": reg["drive"],
                    "updated": memory["phase"] == 0,
                }
            )
            key = F.normalize(previous, dim=-1, eps=1e-6)
            queries = F.normalize(local, dim=-1, eps=1e-6)
            episode = self.episodes.write(memory, key, effect, valid)
            state.update(episode)
            recall = self.episodes(queries, episode)
            if intervention == "no_recall":
                recall = torch.zeros_like(recall)
            bias = genes.get("plasticity", 0.0)
            if isinstance(bias, Tensor) and bias.shape != (*valid.shape, 1):
                raise ValueError(
                    "Plasticity requires one inherited scalar per organism"
                )
            weights, rate = self.plastic.write(
                memory["weights"],
                key,
                effect,
                torch.cat([h, reg["pool"]], -1),
                valid,
                bias,
            )
            if intervention == "no_plasticity":
                weights = torch.zeros_like(weights)
                rate = torch.zeros_like(rate)
            state["weights"] = weights
            estimate = self.plastic(queries, weights)
            signals.update(
                {"recall": recall, "estimate": estimate, "learning_rate": rate}
            )
            extra = [
                recall,
                estimate,
                reg["pool"].unsqueeze(-2).expand(*x.shape[:-1], -1),
            ]
        recurrent = self.cell(
            torch.cat(cell_in, -1).flatten(0, 1), h.flatten(0, 1)
        ).view_as(h)
        state["hidden"] = recurrent
        context = recurrent.unsqueeze(-2).expand(*x.shape[:-1], -1)
        interaction = self.query(recurrent).unsqueeze(-2) * local
        features = self.integrate(torch.cat([local, context, interaction, *extra], -1))
        logits = self.policy(features).squeeze(-1)
        forecast = self.predict(features).sigmoid()
        logp = logits.log_softmax(-1)
        probability = logp.exp()
        if forced is not None:
            choice = forced
        elif draw is None:
            choice = logits.argmax(-1)
        else:
            choice = categorical(probability, draw)
        state.update(
            {
                "chosen": at_site(local, choice),
                "forecast": at_site(forecast, choice),
                "experienced": torch.ones_like(valid),
            }
        )
        signals.update(
            {
                "logits": logits,
                "log_prob": logp.gather(-1, choice[..., None]).squeeze(-1),
                "entropy": -(logp * probability).sum(-1),
                "value": self.value(
                    torch.cat([recurrent, features.mean(-2)], -1)
                ).squeeze(-1),
                "forecast": state["forecast"],
                "error": error,
            }
        )
        return Decision({"site": choice}, state, signals)

    def forward(self, observations, memory, genes, rng):
        x = observations["sites"]
        draw = None if self.greedy else rng.uniform(*x.shape[:2], dtype=x.dtype)
        return self.step(
            observations, memory, genes, draw=draw, intervention=self.intervention
        )


class FieldPolicy(SiteBrain):
    """Append recall at every receptor before the site policy chooses a port.

    The site specification counts raw measurements. The inner policy sees
    those channels and a learned vector about previous fields at that cue.
    """

    def __init__(self, spec: SiteSpec, field: FieldSpec, **options):
        if spec.features != field.channels:
            raise ValueError("Field memory must read the raw receptor channels")
        super().__init__(
            replace(spec, features=spec.features + field.values), **options
        )
        self.raw_spec = spec
        self.field_memory = FieldMemory(field)

    def initial(self, layout, genes):
        return {
            **super().initial(layout, genes),
            "field": self.field_memory.initial(layout),
        }

    def step(
        self,
        observations,
        memory,
        genes,
        *,
        draw=None,
        intervention="intact",
        forced=None,
    ):
        x = observations["sites"]
        if intervention == "reset":
            memory = self.initial(
                Layout(*x.shape[:2], device=x.device, dtype=x.dtype), genes
            )
            intervention = "intact"
        recall, matrix, signals = self.field_memory(x, memory["field"])
        if intervention == "no_field":
            recall = torch.zeros_like(recall)
            matrix = torch.zeros_like(matrix)
            intervention = "intact"
        choice = super().step(
            {**observations, "sites": torch.cat((x, recall), -1)},
            memory,
            genes,
            draw=draw,
            intervention=intervention,
            forced=forced,
        )
        return Decision(
            choice.actions,
            {**choice.memory, "field": matrix},
            {**choice.signals, **signals, "field_recall": recall},
        )


def budget(spec: SiteSpec, *, slots: int = 1):
    """Trainable parameters and explicit, non-parameter memory per batch."""
    with torch.random.fork_rng(devices=[]):
        brain = SiteBrain(spec)
    state = brain.initial(Layout(1, slots, device=torch.device("cpu")), {})
    return {
        "parameters": sum(p.numel() for p in brain.parameters() if p.requires_grad),
        "private_bytes": sum(v.numel() * v.element_size() for v in state.values()),
    }


def recurrent_match(spec: SiteSpec) -> SiteSpec:
    """Choose GRU and decoder widths close to the modular trainable budget."""
    if not spec.modular:
        return spec
    target = budget(spec)["parameters"]
    options = [
        replace(spec, modular=False, working=h, decoder=d)
        for h in range(spec.working, spec.working + 16)
        for d in range(max(4, spec.decoder - 8), spec.decoder + 9)
    ]
    return min(
        options,
        key=lambda x: (
            abs(target - budget(x)["parameters"]),
            abs(x.decoder - spec.decoder),
        ),
    )
