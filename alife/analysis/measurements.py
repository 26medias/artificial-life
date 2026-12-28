"""Lossless portable arrays for small measured quantities in JSON records."""

import base64
import sys
from array import array

import torch


def encode_floats(values):
    """Retain all measurements as little-endian float32."""
    if values.dtype != torch.float32 or not values.isfinite().all():
        raise ValueError("Use finite float32 values")
    raw = array("f", values.flatten().tolist())
    if sys.byteorder != "little":
        raw.byteswap()
    return base64.b64encode(raw.tobytes()).decode("ascii")


def floats(data, shape):
    raw = array("f")
    raw.frombytes(base64.b64decode(data, validate=True))
    if sys.byteorder != "little":
        raw.byteswap()
    if len(raw) != shape.numel():
        raise ValueError("Unexpected number of measurements")
    x = torch.frombuffer(raw, dtype=torch.float32).view(shape)
    if not x.isfinite().all():
        raise ValueError("Nonfinite measurements")
    return x.double()


def encode(array):
    raw = array.byte()
    if not torch.equal(raw.to(array.dtype), array):
        raise ValueError("Expected exact unsigned byte measurements")
    return base64.b64encode(bytes(raw.flatten().tolist())).decode("ascii")


def decode(data, shape):
    raw = bytearray(base64.b64decode(data, validate=True))
    if len(raw) != shape.numel():
        raise ValueError("Wrong number of subjects, decisions or signals")
    return torch.frombuffer(raw, dtype=torch.uint8).long().view(shape)
