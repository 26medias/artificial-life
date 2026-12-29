# When the dangerous visitor changes

[Try the switch](https://26medias.github.io/artificial-life/reversal.html) · [First bite experiment](METHODS.md) · [Glossary](GLOSSARY.md) · [Data](results/reversal.json) · [Training and evaluation](alife/reversal.py)

**What if the best way to avoid danger keeps you from finding out it’s gone?** Imagine a creature bitten by a coral visitor. It learns to stay away. Now the blue visitor becomes dangerous and the coral one becomes safe. Nobody tells the animal about the switch.

That switch is a **reversal**. The animal can learn about it only from a touch. Staying away might save it from a bite, but it can also cost a meal and a chance to discover that the old danger has passed. This is what we mean by **partial feedback**. Here we compare ways of updating memory while keeping the trained movement networks fixed.

## Follow two visits

The [illustrated example](https://26medias.github.io/artificial-life/reversal.html) calls the creature **Clover**. After four pairs, coral becomes harmless. Clover still avoids it on visit 9. Blue comes next, twice in a row. Can you get Clover to escape the second time?

- **Remember the last bite** gives the first blue bite a chance to replace the old warning about coral.
- **Lock the old memory** keeps the warning about coral even when a blue touch hurts.
- **Let the first blue touch be safe** changes the outcome of a touch. The risky visitor sometimes gets close without biting. This leaves the last bite unchanged.
- **Use a trained memory network** lets a neural network decide how strongly to respond to each color. Its score for blue changes from about 2% to 99% in this example. This is a score for which visitor is dangerous. Even a dangerous visitor can make a harmless touch.

The [browser](docs/reversal-scene.js) runs a chosen sequence of colors and bite opportunities with one movement policy (cost 4, seed 2) and fixed starting positions. It shows the first touch or the full chase if Clover escapes. The simulator finishes all 32 steps before the next visit. We [check the browser’s movements, recall and contacts](tests/test_reversal.py) against the Python simulator for each of the five memory settings. The [chart](https://26medias.github.io/artificial-life/reversal.html#measurements) comes from a separate population test with randomized visits and starting positions.

## Design

An animal encounters eight pairs of visitors. A pair contains one of each color in randomized order. The risky color changes after pair four in the reversal condition. In the matched control it stays the same. A risky visitor can injure the forager with probability 0.8 on contact. The draw applies for the entire encounter. The safe visitor never injures it.

The forager gets no clock, reversal flag or ground-truth danger input. We reset body state and geometry every 32 steps, preserving memory. Only an actual contact produces an observation for the memory module. Memory writes commit at the end of each encounter, including for the single-slot model. The body can register pain immediately. The [first study](METHODS.md) uses immediate writes and a deterministic bite. Its results have a different denominator and protocol.

Each of the 15 existing PPO policies runs all combinations of two regimes and five memory settings, with 2,048 initial lives per cell. We reuse seed 417 to match initial assignments, order, geometry and the bite draw. Each policy sees the same latent variables across conditions. Its actions determine whether it gets to observe the outcome. The evaluation uses deterministic mean actions.

| Memory setting | Update and readout |
|---|---|
| Last bite | Store the most recent injurious color and query it on the next approach |
| GRU, continuous | Read the recurrent network's score for the approaching color |
| GRU, thresholded | Use the same network and convert each score above 0.5 to one, the rest to zero |
| Frozen | Use the last-bite rule for four pairs, then stop updating it |
| No recall | Suppress all retrieval |

The sensor, endocrine network and actor weights stay fixed within each comparison. All memory states start empty. The current visitor's perceived color is matched against a signed color cue with the same Gaussian similarity function used in the original assay. GRU recall scales that match by its predicted score.

### Contact network

An 8-unit GRU takes the observed color and binary injury flag on each physical contact. A two-output linear head predicts which color is currently dangerous, with independent sigmoid scores. Supervised pretraining uses synthetic contact histories with a random initial assignment and per-sequence switch probabilities drawn uniformly from 0 to 0.21. Each event samples a visitor color independently. The labels describe the current assignment after that contact. The simulator never passes labels to the deployed network.

Training used 800 Adam updates, learning rate 0.012, batches of 512 histories of 24 contacts, seed 716. The trained model achieved **92.59%** accuracy on the current color after contact in a new synthetic batch of 4,096 histories, counted over all 24 positions. This is an easier task than choosing how to move. The deployed animal sometimes avoids contact, and the paired visitor schedule differs from the independent training draws.

## What happened after the switch?

Mean percentage of risky encounters ending in injury, giving each movement policy equal weight. Pair 4 is the last pair before reversal. Food measures the average fraction of maximum intake during the final harmless encounter.

| Setting | Pair 4 | Pair 5 | Pair 6 | Pair 7 | Pair 8 | Safe food, pair 8 |
|---|---:|---:|---:|---:|---:|---:|
| Last bite | 22.32 | 58.62 | 29.80 | 23.68 | 22.23 | 81.77% |
| GRU, continuous | 32.91 | 49.23 | 37.70 | 34.25 | 32.95 | 64.16% |
| GRU, thresholded | 22.19 | 58.58 | 29.79 | 23.67 | 22.24 | 81.77% |
| Frozen | 22.32 | 58.62 | 59.64 | 59.22 | 58.14 | 62.66% |
| No recall | 58.83 | 58.62 | 59.64 | 59.22 | 58.14 | 81.85% |

The last-bite rule recovered most of its advantage by the next risky encounter. In the stable control its final bite rate was 22.24%. Frozen memory and no recall produced the same final reversal bite rate, but the frozen rule gave up more food around the formerly dangerous color.

**The readout mattered.** Continuous scores gave lower injury rates on the first switched pair and worse rates by the last. The controller had trained mostly with near-binary memories. Recall affects secretion and a separate uncertainty feature, so replacing probabilities with binary inputs changes multiple pathways. We tested the threshold after seeing the continuous result. It nearly eliminated the final difference, a hypothesis-generating result that needs evaluation on new policies and reversal schedules.

Only the memory module is recurrent in this comparison. We have one learned GRU checkpoint, several movement policies sharing training conditions, and a task with exactly two mutually exclusive threats. The experiment cannot establish general superiority of an architecture, psychological fear, or the performance of a parameter-matched end-to-end recurrent control policy. The 2,048 replicates reduce within-policy noise. They do not provide 2,048 independent trained networks.

## Reproduction

From the repository root with [PyTorch installed](README.md#reproduce), run the following. The published evaluation ran on CUDA. The CPU and GPU use different random number streams. The public JSON stores the 15 individual policy results for every pair, including safe and risky contact rates.

```bash
mkdir -p runs
python -m alife.reversal --worlds 2048 --output runs/reversal.json
```

To retrain the memory network and rebuild the data shown in the viewer, use the following in a working copy. These commands replace tracked files.

```bash
python -m alife.reversal --train --worlds 2048
node tools/reversal.cjs
```

In the contact playground below the chart you can feed your own encounters to the exported memory network. The bars normalize the two scores to fill the available width. The text shows both original values.
