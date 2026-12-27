# Artificial Life · One bite later

[**Run the experiment in your browser →**](https://26medias.github.io/artificial-life/) · [Methods](METHODS.md) · [Raw results](results/) · [Training code](alife/train.py)

A forager has one food patch and two visitors. Both approach the same way. One bites. Which color bites changes with each lifetime. **Can the forager use a single injury to decide when to leave food behind?**

[![The top-down simulator with live alarm and stress signals](results/lab.png)](https://26medias.github.io/artificial-life/)

### Try a counterfactual

1. Watch **First contact**, then **Same visitor**. The first bite stores the visitor's perceived color. The second encounter resets the body and preserves that memory.
2. Choose **Block recall**. The viewer runs the same approach again with the same weights. Watch the trajectories separate.
3. Select **Other visitor** and **Swap memory cues**. A false alarm now costs the forager time at the food patch.
4. Compare seeds **1** and **2** under injury cost 4. Both avoid most bites in the test. Only one depends heavily on recall.

The demo runs all 15 policies locally. Open [docs/index.html](docs/index.html) from a local clone for offline use. The default policy (cost 4, seed 2) was selected to illustrate the memory effect.

## Result · A low bite rate can hide very different behavior

In the default policy, **8 of 4,096** second danger encounters ended in a bite. Blocking recall raised that count to **4,096**. Blocking both hormones had the same effect. With a harmless visitor, the intact policy collected 93.7% of the maximum food.

Seed 1 under the same training condition avoided almost every first bite. It rarely acquired a memory. Blocking recall left the test bite rate unchanged, and it collected just 51.4% of the available food around a harmless visitor. A single survival score would make these policies look nearly identical.

![Per-seed injury rates and foraging performance, with matched interventions](results/assay.svg)

Each cell summarizes 4,096 held-out lives for one trained policy. Each test starts from a copy of the first encounter's memory. The denominator includes creatures that escaped their first encounter unhurt. Fast tests increase visitor speed by 50%. [Column definitions and controls](METHODS.md#evaluation).

| Training condition | Test bite rate | Recall blocked | Fast test bite rate | Safe food intake |
|---|---:|---:|---:|---:|
| [Injury cost 4](results/cost4.json) | 0.42% | 40.42% | 77.36% | 69.14% |
| [Injury cost 2](results/cost2.json) | 42.59% | 100% | 97.94% | 94.16% |
| [Cost 4, varied speed](results/varied.json) | 40.00% | 80.00% | 57.63% | 81.60% |

These are arithmetic means over five training seeds. Lowering the penalty favored staying near food. Two policies in that group were bitten in every danger test. Varying pursuit speed during training improved the average fast test result, with a large cost at normal speed. These are exploratory comparisons with substantial seed sensitivity.

## What learns?

- **Shared brain.** A neural autoencoder compresses relative motion, food cues and appearance. A second network reads three frames, recalled injury and pain to regulate two decaying signals. PPO learns continuous movement from food, effort and injury rewards.
- **Individual state.** One episodic memory stores a visual cue on injury. The policy uses four explicit affect variables and four learned latent features. No optimizer runs during a creature's life.
- **Built-in assumptions.** The programmer supplies the memory rule, the teaching target for secretion and the pursuit dynamics. The agent learns how to act with those signals. The assay tests conditioned behavior. It cannot establish that a creature experiences fear or that this architecture outperforms simpler recurrent policies.

## Reproduce

Tested with Python 3.12, PyTorch 2.7.1 and Node.js 24. Use the repository root as the working directory. The following CPU setup supports evaluation and small training runs.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt --index-url https://download.pytorch.org/whl/cpu
python -m unittest discover -v
python -m alife.evaluate --bundle cost4
```

Node.js enables the Python vs. browser trajectory test. The other tests require only PyTorch. To re-evaluate every public policy and compare to the recorded results, run the following in Bash.

```bash
mkdir -p runs
for g in cost4 cost2 varied; do
    python -m alife.evaluate --bundle "$g" > "runs/$g-check.json"
    diff -u "results/$g.json" "runs/$g-check.json"
done
```

For CUDA training, install the matching PyTorch wheel in a fresh environment. The original runs used the `cu126` index in place of `cpu`. Training selects CUDA when available.

```bash
python -m alife.train --seed 2 --out runs/example.json
python -m alife.evaluate runs/example.json
./sweep.sh                  # all 15 runs, or pass a single condition such as varied
```

Training writes new checkpoints under `runs/`. The bundled evaluation uses deterministic actions on CPU. Small floating-point differences can change contact events across platforms. [Methods and regeneration instructions](METHODS.md) describe the exact setup.

## Next experiment

Give each forager several encounters, reverse the color association mid-life, and compare against a parameter-matched GRU given the same sensory history and pain signals. Measure how many mistakes each policy needs to recover and how much food it gives up while relearning.
