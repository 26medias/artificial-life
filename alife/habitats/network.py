"""An alternative to Cartesian space with a fixed number of outgoing ports."""

from __future__ import annotations

import torch

from alife.core import Body, Founders, Sensor

from .resource import Budget, ResourceWorld


def links(nodes: int, offsets: tuple[int, ...]) -> torch.Tensor:
    """Directed cyclic graph. Offset zero permits remaining at the current node."""
    if nodes < 1 or not offsets:
        raise ValueError("Positive node and port counts are required")
    return (torch.arange(nodes)[:, None] + torch.tensor(offsets)[None, :]) % nodes


class Network(ResourceWorld):
    def __init__(
        self,
        edges: torch.Tensor,
        founders: dict[str, int],
        budget: Budget | None = None,
        *,
        stock=0.14,
        regrowth=0.04,
    ):
        super().__init__(founders, budget or Budget(), regrowth=regrowth)
        if (
            edges.ndim != 2
            or min(edges.shape) < 1
            or edges.dtype != torch.long
            or ((edges < 0) | (edges >= edges.shape[0])).any()
        ):
            raise ValueError("Each [node, port] must name a valid destination node")
        self.register_buffer("edges", edges)
        self.stock = stock

    def initialize(self, layout, rng):
        ceiling = self.stock * (
            0.05 + 1.9 * rng.uniform(layout.worlds, len(self.edges), dtype=layout.dtype)
        )
        return {
            "ceiling": ceiling,
            "stock": ceiling.clone(),
            "links": self.edges.expand(layout.worlds, -1, -1),
        }

    def place(self, layout, count, rng):
        node = (rng.uniform(*layout.shape) * len(self.edges)).long()
        return Founders(
            layout.founders(count),
            {"node": node, "energy": layout.full(self.budget.founder_energy)},
        )

    def travel(self, fields, body, intent):
        node = body["node"]
        world = torch.arange(node.shape[0], device=node.device)[:, None]
        destination = fields["links"][world, node, intent["port"]]
        return {"node": torch.where(intent["move"], destination, node)}

    def distribute(self, stock, moved, demand, keys):
        nodes = torch.cat([moved[k]["node"] for k in keys], 1)
        request = torch.cat([demand[k] for k in keys], 1)
        total = torch.zeros_like(stock).scatter_add_(1, nodes, request)
        factor = (stock / total.clamp_min(torch.finfo(stock.dtype).tiny)).clamp(
            0.0, 1.0
        )
        gains = request * factor.gather(1, nodes)
        split = gains.split([demand[k].shape[1] for k in keys], 1)
        return (stock - total).clamp_min(0), dict(zip(keys, split, strict=True))

    def disperse(self, fields, body, rng):
        port = (rng.uniform(*body["node"].shape) * self.edges.shape[1]).long()
        world = torch.arange(port.shape[0], device=port.device)[:, None]
        return {"node": fields["links"][world, body["node"], port]}


class PortReceptors(Sensor):
    """Measure the local field through each port without revealing node IDs."""

    def __init__(self, field="stock"):
        super().__init__()
        self.field = field

    def forward(self, state, group, rng):
        node = state.groups[group].body["node"]
        graph = state.fields["links"]
        adjacent = graph.gather(1, node[..., None].expand(-1, -1, graph.shape[-1]))
        values = state.fields[self.field].gather(1, adjacent.flatten(1))
        return {"samples": values.view(*adjacent.shape, 1)}


class Hopper(Body):
    def __init__(self, *, maintenance=0.004, uptake=0.023, work=0.001):
        super().__init__()
        self.maintenance = maintenance
        self.uptake = uptake
        self.work = work

    def develop(self, layout, placement, genes, rng):
        return {**placement, "intake": layout.zeros()}

    def forward(self, body, actions, genes, rng):
        opening = actions["open"].clamp(0.0, 1.0)
        value, port = actions["ports"].max(-1)
        move = value > 0.0
        return {
            "demand": self.uptake * opening,
            "move": move,
            "port": port,
            "cost": self.maintenance + self.work * move.to(opening.dtype),
        }
