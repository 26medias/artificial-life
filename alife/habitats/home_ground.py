"""Replant an ancestral material catalog in a newly drawn community."""

from dataclasses import replace

from alife.habitats import nursery as h

GROUNDS = ("home", "reversed", "unfamiliar")


class Ground(h.Nursery):
    """The source of materials and existence of founders only affect setup."""

    def __init__(self, census, spectra, labels, occupied, ground):
        cfg = census.scene
        worlds = len(occupied)
        if (
            ground not in GROUNDS
            or not cfg.predictable
            or spectra.shape != (worlds, cfg.materials, cfg.channels)
            or labels.shape != (worlds, cfg.materials)
            or occupied.shape != (worlds,)
        ):
            raise ValueError(
                "Supply the ancestral catalog and occupancy of every world"
            )
        super().__init__(cfg, census.law, census.founders)
        self.ground = ground
        self.register_buffer("spectra", spectra)
        self.register_buffer("labels", labels)
        self.register_buffer("occupied", occupied)

    def catalog(self, layout, rng):
        fresh = super().catalog(layout, rng)
        return {
            "spectra": fresh["spectra"]
            if self.ground == "unfamiliar"
            else self.spectra,
            "effects": ~self.labels if self.ground == "reversed" else self.labels,
        }

    def start(self, layouts, rng):
        setup = super().start(layouts, rng)
        pop = setup.groups[h.GROUP]
        active = pop.active & self.occupied[:, None]
        return replace(setup, groups={h.GROUP: replace(pop, active=active)})
