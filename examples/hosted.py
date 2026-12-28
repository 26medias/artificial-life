"""Drive an external simulation with a previously trained, recurrent controller."""

from pathlib import Path

import torch

from alife.core import BrainBatch
from alife.experiments.adaptation import restore

POLICY = Path("results/adaptation/policies/hybrid-401.json.gz")


@torch.inference_mode()
def run(*, reorder=True):
    controller, _ = restore(POLICY)
    brains = BrainBatch(controller, capacity=3)
    state = brains.start(seed=319)
    # The host owns a circular track. A body measures the surfaces to its
    # left, below it and to its right. It can move to any one and sample it.
    scene = torch.Generator().manual_seed(711)
    texture = torch.rand(12, 6, generator=scene) * 2 - 1
    harmless = torch.randperm(12, generator=scene) < 6
    position = {21: 1, 52: 7}
    feedback = {uid: [0.0, 0.0] for uid in position}
    history = []
    for tick in range(16):
        if tick == 11:
            # The effect of each surface reverses. The texture is unchanged.
            harmless = ~harmless
        if tick == 8:
            # A new individual at the old location starts with no experience.
            position[77] = position.pop(21)
            del feedback[21]
            feedback[77] = [0.0, 0.0]
        ids = sorted(position, reverse=bool(reorder and tick % 2))
        sites = [
            [(position[uid] + offset) % len(texture) for offset in (-1, 0, 1)]
            for uid in ids
        ]
        senses = {
            "sites": texture[torch.tensor(sites)].unsqueeze(0),
            "feedback": torch.tensor([[feedback[uid] for uid in ids]]),
        }
        reply = brains(state, torch.tensor([ids]), senses)
        state = reply.state
        # The hidden effects, world positions, IDs and tick are never supplied
        # as sensory channels. A body feels its own contact on the next tick.
        choices = reply.actions["site"][0].tolist()
        frame = {}
        for row, uid in enumerate(ids):
            cell = sites[row][choices[row]]
            position[uid] = cell
            good = bool(harmless[cell])
            feedback[uid] = [float(good), float(not good)]
            frame[uid] = {
                "choice": choices[row],
                "cell": cell,
                "gain": 1 if good else -1,
                "slot": int(reply.slots[0, row]),
                "levels": reply.signals["levels"][0, row].tolist(),
                "prediction_error": reply.signals["error"][0, row].tolist(),
            }
        history.append(frame)
    return history


if __name__ == "__main__":
    torch.set_num_threads(2)
    lives = run()
    assert lives == run(reorder=False)
    print("Reordering the host rows preserved all actions and recorded signals.")
    print("Tick   ID  Slot   Cell  Outcome   Four regulatory levels")
    for t in (0, 1, 7, 8, 9, 11, 12, 15):
        for uid, data in sorted(lives[t].items()):
            levels = "  ".join(f"{x:.3f}" for x in data["levels"])
            print(
                f"{t:4d} {uid:4d} {data['slot']:5d} {data['cell']:6d} {data['gain']:+8d}   {levels}"
            )
