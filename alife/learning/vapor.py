"""Encounter rollouts with stationary deposits from moving sources."""

from alife.habitats.vapor import CHEMISTRY, Alternating, Deposits, Exposure
from alife.learning.encounters import Course


class TrailCourse(Course):
    def __init__(self, cfg, device, *, exposure=None, chemistry=CHEMISTRY):
        if exposure is None:
            exposure = Exposure()
        super().__init__(
            cfg, device, sensor=lambda c: Alternating(c, exposure, chemistry)
        )
        # Omit an unobserved field from sight-only training. The full engine
        # tracks it even when the receptors stay closed.
        self.deposits = Deposits(cfg, chemistry) if exposure.uses_odor else None

    def initial(self, data):
        fields, body = super().initial(data)
        if self.deposits is not None:
            fields = self.deposits.empty(fields)
        return fields, body

    def observe(self, fields, body, tick):
        return self.eye.observe(fields, body, tick)

    def advance(self, fields, body, actions, t):
        new, body, events = super().advance(fields, body, actions, t)
        if self.deposits is not None:
            new = self.deposits.update(fields, new)
        return new, body, events
