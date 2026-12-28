"""A sensory boundary for organisms using optical bands and private touch."""

from alife.core import Engine, Organism
from alife.habitats.encounters import Encounters, FieldOfView, Motor


class SpectralEye(FieldOfView):
    """Keep all directions. Range, object motion and presence stay inside the sensor."""

    def __init__(self, cfg):
        if cfg.measure_speed:
            raise ValueError("This body senses no direct optical or tactile speed")
        super().__init__(cfg)

    def observe(self, fields, body):
        raw = super().observe(fields, body)
        return {
            k: raw[k]
            for k in ("spectrum", "last_touch", "feedback", "velocity", "fatigue")
        }


def build(cfg, controller, *, debug=False):
    world = Encounters(cfg)
    subject = Organism(1, SpectralEye(cfg), controller, Motor(cfg))
    return Engine(world, {world.group: subject}, debug=debug)
