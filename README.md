# Artificial Life

A [general-purpose artificial life research framework](MISSION.md) for studying how bodies, experience, internal signals and evolution shape behavior.

[**Headless framework**](FRAMEWORK.md) · [Research log](research/README.md) · [Replay paired worlds](https://26medias.github.io/artificial-life/inspect.html) · [Browser experiments](#browser-experiments)

## Start with the engine

The PyTorch runtime separates the habitat, body, receptors, controller and inheritance. It can run parallel worlds on CPU or GPU. The first compatibility test uses a common local response in continuous 2D and 3D environments and on a graph. It exercises reproduction, competition, death and individual state without a renderer.

```bash
python -m examples.transfer --steps 400 --worlds 32
```

See the [installation and extension guide](FRAMEWORK.md) and [transfer results](research/README.md). The transfer example uses a designed policy. It tests software interfaces, not the emergence of intelligence.

## Can groups discover flocking?

We selected 40 neural weights for time alive under pursuit. There was no reward for alignment or proximity. With direct strikes, selection favored groups traveling in the same direction while **increasing** the distance between neighbors. When nearby bodies could interfere with targeting, groups clustered tightly and traveled in different directions.

[![Agreement and spacing of selected and unselected groups, with survival controls](results/collective/alignment.png)](research/coordination.md)

[Inspect paired worlds](https://26medias.github.io/artificial-life/inspect.html) · [Read the evidence and limitations](research/coordination.md) · [Reproduce the experiments](research/collective.md)

## Learning within one life

A material can nourish one individual and hurt another. Its effects can change during a life. A modular controller combines attention, neural secretion, explicit decay, episodic recall and private online weight changes. The same trained weights encounter fresh sensory signatures in each world.

[![A reversal exposes the cost of a previous preference and shows how quickly a single experience fades](results/adaptation/learning.png)](research/adaptation.md)

Across five training seeds, the hybrid averaged **0.591 net benefit per decision**. A recurrent baseline with nearly the same parameter count averaged 0.478. A much larger recurrent model with comparable private storage reached 0.535. Resetting all private state brought scores near chance. Removing endocrine signaling barely changed this task's score. The study separates those findings from claims about emotion or survival.

```bash
python -m examples.experience
python -m alife.experiments.evaluate_adaptation --root results/adaptation/policies
```

[Methods and limitations](research/adaptation.md) · [Sensory transfer](research/perception.md) · [Replay one life](FRAMEWORK.md#inspect-replay-and-intervene)

[How long should a memory last?](research/retention.md) Updating similar cues in the same five entries preserved a strong response through 64 contacts with three recurring materials. With 64 distinct materials it failed. Larger stores helped in stable environments but could keep an organism acting on obsolete information.

## From personal memory to inheritance

The same frozen controller can operate in a spatial habitat with limited local stores, births and deaths. [Changing the body](research/mosaic.md) reveals a failure mode. Momentum can carry an organism past the material it sensed. Moving its receptor tips to the possible landing points more than doubled mean net benefit in the tested body.

[Can selection find a useful placement?](research/inheritance.md) After roughly 19 generations, descendants with inherited receptor traits outperformed founders in fresh worlds with empty memories. The advantage depended on the motor they evolved with. A control that redraws each newborn's traits and a neutral genetic marker help isolate what inheritance contributed.

## Browser experiments

[Living colony](https://26medias.github.io/artificial-life/) · [Conditioning lab](https://26medias.github.io/artificial-life/conditioning.html) · [Reversal study](https://26medias.github.io/artificial-life/reversal.html) · [Game API](ECOSYSTEM.md#embed-a-single-forager)

The earlier prototype uses an NPC controller and a persistent 2D ecosystem to study memory, internal signals and competition. These experiments have their own task-specific interfaces. They remain available for reproduction and comparison.

[![A selected forager after a bite, showing its view, alarm, stress and learned associations](results/colony.png)](https://26medias.github.io/artificial-life/)

## Follow a lifetime

Select a forager and choose **Vision**. A rock can hide its food source. Switch to **Food scent** to see what information remains. Under **Genes & ancestry**, find its inherited policy and five traits. A newborn gets its parent's policy and a fresh memory.

**Save world** creates a checkpoint. Swap the dangerous visitor color, run forward, then restore and repeat with recall blocked. You can change food values, regrowth, mutation and learning while the population runs. For offline use, open [docs/index.html](docs/index.html) from a clone.

The habitat has continuous movement, limited perception, food competition, injury, recovery, reproduction and death. Its foragers combine shared PPO policies with individual hormone dynamics, contact memory and learned food preferences. Pursuing visitors, attention, metabolic costs and reproduction use explicit rules. The shared neural weights are fixed during each life.

### Run without a browser

Node.js 24 is sufficient. No package install or GPU is required for inference.

```bash
mkdir -p runs
node tools/ecosystem.cjs --seed 31 --steps 3000 --save runs/colony.json
node tools/ecosystem.cjs --load runs/colony.json --steps 6000 --reverse 4200 --csv runs/history.csv
node --test tests/*.cjs
```

Open the JSON file in the viewer or fork it into new runs. See the [engine guide and single-agent API](ECOSYSTEM.md) for integration, timing, inherited traits and the limits of the simulator.

### Population check

Twenty founders, ten simulated days, one change of danger, six world seeds per memory setting. All 24 colonies persisted, with **5 to 33 survivors** at the end. Mean final population ranged from 19.3 with recall blocked to 22.5 with last-bite recall. These worlds helped tune the energy budget. They illustrate the resource dynamics and do not constitute an independent test of evolutionary improvement. [Population traces](results/population.csv)

## Experiment 02 · When danger changes color

[Explore all policies](https://26medias.github.io/artificial-life/reversal.html) · [Protocol](REVERSAL.md) · [Raw metrics](results/reversal.json)

What happens when a memory becomes a liability? Halfway through 16 visits, the dangerous color switches. We keep the actor fixed and change the memory readout. In the last pair, the average bite rate is **32.95%** with continuous GRU scores and **22.24%** after applying a 0.5 threshold to the same scores. Remembering the last bite alone reaches **22.23%**. The actor trained mostly with near-binary retrieval, making this a useful test of how two learned modules communicate.

## Experiment 01 · One bite later

[Open the conditioning lab](https://26medias.github.io/artificial-life/conditioning.html) · [Methods](METHODS.md) · [Training code](alife/train.py)

A forager has one food patch and two visitors. Both approach the same way. One bites. Which color bites changes with each lifetime. **Can the forager use a single injury to decide when to leave food behind?**

[![The top-down simulator with live alarm and stress signals](results/lab.png)](https://26medias.github.io/artificial-life/conditioning.html)

### Try a counterfactual in the conditioning lab

1. Watch **First contact**, then **Same visitor**. The first bite stores the visitor's perceived color. The second encounter resets the body and preserves that memory.
2. Choose **Block recall**. The viewer runs the same approach again with the same weights. Watch the trajectories separate.
3. Select **Other visitor** and **Swap memory cues**. A false alarm now costs the forager time at the food patch.
4. Compare seeds **1** and **2** under injury cost 4. Both avoid most bites in the test. Only one depends heavily on recall.

The demo runs all 15 policies locally. Open [docs/conditioning.html](docs/conditioning.html) from a local clone for offline use. The default policy (cost 4, seed 2) was selected to illustrate the memory effect.

### Result · A low bite rate can hide very different behavior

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

### What learns in this assay?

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

Node.js enables the Python vs. browser trajectory test. The Python-only tests require only PyTorch. Run the ecosystem tests separately with `node --test tests/*.cjs`. To re-evaluate every public policy and compare to the recorded results, run the following in Bash.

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

## Open questions

The present simulator transfers policies trained in short pursuit episodes into a persistent world. Three open questions guide the next stage.

- Does training directly on lifelong energy balance transfer better than the short pursuit objective?
- Can a recurrent controller trained end to end outperform the modular model at the same parameter and experience budget?
- Which inherited traits persist when descendants and founders face identical, previously unseen environments?
