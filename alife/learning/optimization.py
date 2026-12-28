"""Training on batched, fixed-length trajectories with optional CUDA replay."""

import torch


class TrajectoryOptimizer:
    """Optional CUDA graph for a fixed-length differentiable trajectory.

    Schedules and draws are replaced in place. Graph replay overwrites the
    gradients created during capture. Adam runs outside the captured graph.
    """

    def __init__(self, brain, config, *, graph=False):
        self.brain = brain
        self.config = config
        self.optimizer = torch.optim.Adam(brain.parameters(), lr=config.lr)
        self.use_graph = graph
        self.graph = None

    def backward(self, schedule, draws):
        raise NotImplementedError

    def update(self, schedule, draws, index):
        if self.use_graph and index >= 3:
            if self.graph is None:
                self.graph = torch.cuda.CUDAGraph()
                self.static = schedule
                self.draws = draws
                self.optimizer.zero_grad(set_to_none=True)
                with torch.cuda.graph(self.graph):
                    self.stats = self.backward(self.static, self.draws)
            else:
                self.static.copy_(schedule)
                self.draws.copy_(draws)
            self.graph.replay()
            stats = self.stats
        else:
            self.optimizer.zero_grad(set_to_none=True)
            stats = self.backward(schedule, draws)
        norm = torch.nn.utils.clip_grad_norm_(
            self.brain.parameters(), self.config.max_norm
        )
        self.optimizer.step()
        return {**stats, "gradient": norm.detach()}


def fit_batches(trainer, batch, *, every=20, callback=None):
    """Optimize one trajectory per batch and aggregate diagnostic means.

    Keep scalar diagnostics on device between reports. The final partial
    interval is always included. Each call to batch takes a zero-based index
    and returns a fresh schedule and a draw tensor for the training graph.
    """
    if not isinstance(every, int) or every < 1 or trainer.config.batches < 1:
        raise ValueError("Need a positive count of batches per diagnostic")
    names = None
    points = []
    rows = []
    for i in range(trainer.config.batches):
        stats = trainer.update(*batch(i), i)
        if names is None:
            names = tuple(stats)
        if tuple(stats) != names:
            raise ValueError("Diagnostic names must stay fixed during fitting")
        rows.append(torch.stack(list(stats.values())).detach())
        if (i + 1) % every == 0 or i + 1 == trainer.config.batches:
            values = torch.stack(rows).mean(0).cpu()
            if not values.isfinite().all():
                raise FloatingPointError("Nonfinite optimization report")
            point = {"batch": i + 1, **dict(zip(names, values.tolist(), strict=True))}
            points.append(point)
            if callback is not None:
                callback(point)
            rows.clear()
    return points
