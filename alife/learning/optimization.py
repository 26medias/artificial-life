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
