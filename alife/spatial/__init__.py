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

__all__ = [
    "Box",
    "Grid",
    "Image",
    "Surfaces",
    "cast",
    "circle",
    "entry_time",
    "frame2d",
    "normalize",
    "sphere",
]
