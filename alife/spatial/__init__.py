"""Optional continuous-space adapters. The lifecycle has no geometry dependency."""

from .fields import Grid
from .geometry import (
    Box,
    Image,
    Surfaces,
    cast,
    circle,
    entry_time,
    frame2d,
    normalize,
    sphere,
)
from .impact import Impact, Motion, collide

__all__ = [
    "Box",
    "Grid",
    "Image",
    "Impact",
    "Motion",
    "Surfaces",
    "cast",
    "circle",
    "collide",
    "entry_time",
    "frame2d",
    "normalize",
    "sphere",
]
