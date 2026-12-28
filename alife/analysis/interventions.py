"""Temporary time-indexed observations and interventions on module outputs."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager

from torch import Tensor, nn

Response = dict[str, Tensor]
Operation = Callable[[int, Response], Response | None]


@contextmanager
def intercept(
    module: nn.Module, operation: Operation, *, start: int = 0
) -> Iterator[None]:
    """Install a scoped hook for a module called once per simulated tick.

    The operation receives an invocation index and a mapping of output tensors.
    Return only the channels to replace, or None to observe. Neither inputs
    nor the previous private state are changed. Caller must not mutate tensors
    in place, run concurrent simulations on this module, or capture a CUDA
    graph inside this context.
    """
    if start < 0:
        raise ValueError("A clock index cannot be negative")
    step = start

    def apply(_module, _input, output):
        nonlocal step
        t = step
        step += 1
        if not isinstance(output, dict):
            raise TypeError("Expected named tensor outputs")
        replacements = operation(t, dict(output))
        if replacements is None:
            return None
        for k, value in replacements.items():
            if k not in output:
                raise ValueError(f"Unknown output {k}")
            target = output[k]
            if (
                not isinstance(value, Tensor)
                or target.shape != value.shape
                or target.dtype != value.dtype
                or target.device != value.device
            ):
                raise ValueError(f"Cannot change shape, type or device of {k}")
        return {**output, **replacements}

    hook = module.register_forward_hook(apply)
    try:
        yield
    finally:
        hook.remove()
