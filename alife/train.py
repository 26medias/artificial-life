"""Train the sensory bottleneck, endocrine proxy and movement policy in stages."""

import argparse
import json
import time
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from .model import Brain
from .world import STEPS, Arena, senses


def pretrain(brain, device, steps):
    optim = torch.optim.Adam(brain.parameters(), lr=0.006)
    for _ in range(steps):

        def uniform():
            return torch.rand(2048, 1, device=device)

        d, c = uniform() * 2 - 1, uniform() * 1.7 - 0.4
        hue = uniform().round() * 2 - 1
        rest = [uniform() * 2 - 1 for _ in range(4)]
        frames = [
            senses((d + k * c / 8).clamp(-1, 1), c, hue, *rest) for k in (2, 1, 0)
        ]
        z = [brain.encoder(x) for x in frames]
        reconstruction = F.mse_loss(brain.decoder(z[-1]), frames[-1])
        # An explicit teaching prior for secretion, never for movement.
        recall = uniform().round() * (1 - 0.12 * uniform())
        pain = (uniform() < 0.05).float()
        proximity = torch.sigmoid(5 * (0.25 - d + 0.35 * c))
        target = torch.cat((recall * proximity, recall), -1).maximum(pain)
        secretion, _ = brain.secrete([x.detach() for x in z], recall, pain)
        gland_loss = F.binary_cross_entropy(secretion, target)
        optim.zero_grad()
        (reconstruction + gland_loss).backward()
        optim.step()
    print(
        f"reconstruction MSE {reconstruction.item():.6f}, secretion BCE {gland_loss.item():.4f}"
    )


def logprob(action, mean, log_std):
    return (-0.5 * ((action - mean) * (-log_std).exp()).square() - log_std).sum(
        -1, keepdim=True
    )


@torch.no_grad()
def rollout(brain, n, device, injury_cost, varied_speed):
    w = Arena(n, device)
    # Model a previous bite for most lives. Test episodes instead require real contact.
    w.body.key = w.danger
    w.body.written = (w.rand() > 0.2).float()
    if varied_speed:
        w.speed = w.speed * (1 + 0.5 * w.rand())
    frames = []
    for _ in range(STEPS):
        x = w.observe(brain)
        mean = brain.actor(x)
        action = mean + torch.randn_like(mean) * brain.log_std.exp()
        frames.append(
            (
                x,
                action,
                logprob(action, mean, brain.log_std),
                brain.critic(x),
                w.step(action, injury_cost),
            )
        )
    x, action, old, value, reward = [torch.stack(t) for t in zip(*frames, strict=True)]
    advantage = torch.empty_like(value)
    future = gae = 0
    for t in reversed(range(STEPS)):
        gae = reward[t] + 0.98 * future - value[t] + 0.98 * 0.94 * gae
        advantage[t] = gae
        future = value[t]
    returns = advantage + value
    advantage = (advantage - advantage.mean()) / (advantage.std() + 1e-6)
    return [v.flatten(0, 1) for v in (x, action, old, returns, advantage)], reward.sum(
        0
    ).mean()


def train(args):
    torch.manual_seed(args.seed)
    brain = Brain().to(args.device)
    start = time.monotonic()
    pretrain(brain, args.device, args.pretrain)
    params = [*brain.actor.parameters(), *brain.critic.parameters(), brain.log_std]
    opt = torch.optim.Adam(params, lr=0.002)
    for i in range(args.updates):
        batch, reward = rollout(
            brain, args.worlds, args.device, args.injury_cost, args.varied_speed
        )
        for _ in range(4):
            indices = torch.randperm(len(batch[0]), device=args.device)
            for idx in indices.chunk(4):
                x, act, old, returns, adv = [b[idx] for b in batch]
                ratio = (logprob(act, brain.actor(x), brain.log_std) - old).exp()
                objective = torch.minimum(adv * ratio, adv * ratio.clamp(0.8, 1.2))
                loss = (
                    0.5 * F.mse_loss(brain.critic(x), returns)
                    - objective.mean()
                    - 0.002 * brain.log_std.mean()
                )
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(params, 0.5)
                opt.step()
        if (i + 1) % 20 == 0 or i + 1 == args.updates:
            print(
                f"{i + 1}: return {reward.item():.3f}, {time.monotonic() - start:.1f}s",
                flush=True,
            )
            path = Path(args.out)
            path.parent.mkdir(exist_ok=True, parents=True)
            path.write_text(
                json.dumps({k: v.tolist() for k, v in brain.state_dict().items()})
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument("--worlds", type=int, default=1024)
    parser.add_argument("--pretrain", type=int, default=1000)
    parser.add_argument("--varied-speed", action="store_true")
    parser.add_argument("--updates", type=int, default=180)
    parser.add_argument("--injury-cost", type=float, default=4.0)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--out", default="runs/brain.json")
    torch.set_num_threads(2)
    train(parser.parse_args())
