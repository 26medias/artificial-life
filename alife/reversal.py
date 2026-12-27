"""Train a contact-memory module and test whole policies under unannounced reversals."""

import argparse
import json
from pathlib import Path

import torch
from torch import nn

from .evaluate import load_brain
from .export import read_bundle
from .world import STEPS, Arena


class ContactMemory(nn.Module):
    """Update a private state only on physical contact. Inputs are color and injury."""

    def __init__(self):
        super().__init__()
        self.cell = nn.GRU(2, 8)
        self.head = nn.Linear(8, 2)

    def forward(self, x, h=None):
        states, h = self.cell(x, h)
        return self.head(states), h


def batch(n, device, length=24):
    # Each sequence has a different hazard rate. No clock or change signal.
    def random():
        return torch.rand(length, n, 1, device=device)

    flips = random() < torch.rand(1, n, 1, device=device) * 0.21
    danger = ((flips.long().cumsum(0) + random()[:1].round()) % 2).float()
    cue = random().round()
    bite = (cue == danger) & (random() < 0.8)
    x = torch.cat([cue * 2 - 1, bite.float()], -1)
    return x, torch.cat([1 - danger, danger], -1)


def train(device, updates=800):
    torch.manual_seed(716)
    model = ContactMemory().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=0.012)
    for _ in range(updates):
        x, target = batch(512, device)
        prediction, _ = model(x)
        loss = nn.functional.binary_cross_entropy_with_logits(prediction, target)
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        x, target = batch(4096, device)
        logits, _ = model(x)
        print(
            "held-out contact accuracy:",
            (logits.argmax(-1) == target.argmax(-1)).float().mean().item(),
        )
    return model.cpu().eval()


def bundle(path="docs/contact.js"):
    data = (
        Path(path)
        .read_text()
        .strip()
        .removeprefix("const contactWeights = ")
        .removesuffix(";")
    )
    model = ContactMemory()
    model.load_state_dict({k: torch.tensor(v) for k, v in json.loads(data).items()})
    return model.eval()


@torch.no_grad()
def assay(brain, model, mode, reverse, n=1024, device="cpu", seed=417):
    torch.manual_seed(seed)
    w = Arena(n, device)
    initial = w.danger
    hidden = torch.zeros(1, n, 8, device=device)
    risk = torch.zeros(n, 2, device=device)
    metrics = []
    for encounter in range(16):
        if encounter % 2 == 0:
            first = w.sign()
        cue = first if encounter % 2 == 0 else -first
        danger = -initial if reverse and encounter >= 8 else initial
        harmful = cue == danger
        w.start(cue)
        # The chance of a bite is fixed for this entire encounter.
        w.danger = torch.where(w.rand() < 0.8, danger, torch.zeros_like(danger))
        if mode in ("gru", "binary"):
            w.body.key = cue
            w.body.written = torch.where(cue > 0, risk[:, 1:], risk[:, :1])
            if mode == "binary":
                w.body.written = (w.body.written > 0.5).float()
        old = w.body.key, w.body.written
        contact = torch.zeros_like(w.hit)
        for _ in range(STEPS):
            features = w.observe(brain, "amnesia" if mode == "blocked" else "full")
            w.step(brain.actor(features))
            contact |= w.contact
            # Only allow writes between encounters, identical timing for all variants.
            w.body.key, w.body.written = old
        if mode in ("gru", "binary"):
            x = torch.cat((cue, w.hit.float()), -1).unsqueeze(0)
            logits, new_h = model(x, hidden)
            hidden = torch.where(contact.unsqueeze(0), new_h, hidden)
            risk = torch.where(contact, logits[0].sigmoid(), risk)
        elif mode == "slot" or (mode == "frozen" and encounter < 8):
            w.body.hue = cue
            w.body.remember(w.hit)
        metrics.append(
            torch.cat(
                [
                    harmful.float(),
                    w.hit.float(),
                    (~harmful) * w.harvest / STEPS,
                    harmful * contact,
                    (~harmful) * contact,
                ],
                -1,
            ).sum(0)
        )
    # Exactly one safe and one risky visitor in each pair for every agent.
    pairs = torch.stack(metrics).reshape(8, 2, -1).sum(1) / n
    return [
        dict(
            zip(
                ("bites", "safe_food", "risk_contact", "safe_contact"),
                row[1:],
                strict=True,
            )
        )
        for row in pairs.tolist()
    ]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument("--train", action="store_true")
    parser.add_argument("--worlds", type=int, default=1024)
    parser.add_argument("--output", default="results/reversal.json")
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.train:
        model = train(args.device)
        js = json.dumps({k: v.tolist() for k, v in model.state_dict().items()})
        Path("docs/contact.js").write_text("const contactWeights = " + js + ";\n")
    model = bundle().to(args.device)
    data = {"worlds": args.worlds, "policies": {}}
    for group, weights in read_bundle().items():
        for name, state in weights.items():
            brain = load_brain(state).to(args.device)
            key = group + "-" + name
            data["policies"][key] = {
                regime: {
                    mode: assay(
                        brain, model, mode, regime == "flip", args.worlds, args.device
                    )
                    for mode in ("slot", "gru", "binary", "frozen", "blocked")
                }
                for regime in ("stable", "flip")
            }
            print(key, flush=True)
    Path(args.output).write_text(json.dumps(data, indent=2) + "\n")
