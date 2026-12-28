"""An episodic motor with sensory connections acquired during its own life."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from alife.neural.pairing import Pairing
from alife.neural.recall import MemoryMotor, Mobility, orient

DEFAULT = Mobility()


class LearningNavigator(MemoryMotor):
    """Drive by sight when available. Predict the visual query in its absence.

    A record always contains a single measured key, padded with zeros in
    the other space. A dark query can compare directly to old odors and
    use a separate private prediction to compare to old visual impressions.
    No episode contains the predicted key.
    """

    def __init__(
        self,
        bands=6,
        compounds=9,
        spec: Mobility = DEFAULT,
        *,
        frames=4,
        rate=0.1,
        greedy=False,
    ):
        if type(frames) is not int or frames < 1 or compounds < 2:
            raise ValueError(
                "Use a positive history and at least two chemical channels"
            )
        super().__init__(bands + compounds, spec, greedy=greedy)
        self.link = Pairing(compounds, bands, rate=rate)
        self.frames = frames
        self.channels = {"light": bands, "odor": compounds}

    def initial(self, layout, genes):
        return {
            **super().initial(layout, genes),
            "association": self.link.initial(layout),
            **{
                f"recent_{k}": layout.zeros(self.frames - 1, d)
                for k, d in self.channels.items()
            },
        }

    def summaries(self, obs, memory):
        """Summarize complete local arrays without attending to individual objects."""
        state, values = {}, {}
        for name, d in self.channels.items():
            k = "recent_" + name
            previous = memory[k]
            if name not in obs:
                state[k] = torch.zeros_like(previous)
                continue
            x = obs[name]
            if x.shape != (*previous.shape[:-2], self.sites[name], d):
                raise ValueError("Receptor dimensions do not match this body")
            pooled = torch.cat((previous, x.mean(-2, keepdim=True)), dim=-2)
            state[k] = pooled[..., 1:, :]
            value = pooled.mean(-2)
            if name == "odor":
                value = value - value.mean(-1, keepdim=True)
            values[name] = F.normalize(value, dim=-1, eps=1e-6)
        if not values:
            raise ValueError("At least one array must be active")
        return state, values

    def addresses(self, obs, memory):
        state, views = self.summaries(obs, memory)
        w = memory["association"]
        if len(views) == 2:
            w = self.link.observe(w, views["odor"], views["light"])
        state["association"] = w
        if "light" in views:
            name = "light"
            key = F.pad(views[name], (0, self.link.source))
            query = key
        else:
            name = "odor"
            key = F.pad(views[name], (self.link.target, 0))
            query = torch.cat((self.link(w, views[name]), views[name]), -1)
        direction, level = orient(obs[name], getattr(self, name + "_directions"))
        return state, key, query, direction, level
