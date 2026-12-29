# Will regulation learned in a current help a moving body?

[Artificial Life](../README.md) · [Study 80 in the research log](README.md#80--can-a-stationary-feeders-brain-guide-a-moving-body) · [Glossary of worlds and bodies](../GLOSSARY.md#worlds-and-bodies)

> Food used to pass a stationary animal in a current. Now food lies under four feeding tips, and a choice of where to eat can move the animal there. We keep the same trained brain and change what an action does.

**Yes. A body trained to open two inlets could use the same internal signals to stay alive while moving between meals.** With a quarter of missing food restored per step, it lived 36.66 of 48 steps. Freezing its readings of energy and integrity at half capacity reduced that to 24.97. All seven follow-up fits gained time, averaging **11.69 steps** (95% interval 9.48 to 13.68).

[Design](roaming-design.md) · [Body and environment](../alife/habitats/roaming.py) · [Tests](../alife/experiments/roaming.py) · [Data](../results/roaming/summary.json) · [Watch two copies](https://26medias.github.io/artificial-life/inspect.html?record=roaming.json)

**[Give one copy a way to walk](https://26medias.github.io/artificial-life/bloom.html).** Nori is the four-tip feeder from the example below. After the first meal the walker can reach new ground. Try [shore 2](https://26medias.github.io/artificial-life/bloom.html?shore=2) to see a walker starve first. The [guide](../BLOOM.md) explains the body, the brain and how to run both without a browser.

**Can remembering a meal lead to starvation?** [Watch step 4 in a rooted body](https://26medias.github.io/artificial-life/inspect.html?record=roaming.json&tick=4). Both versions just ate five units at tip 4. The left copy remembers that meal and tries the same tip. It gets just 1.25 units there and spends two to stay alive. The right copy tries a different patch. Press **Watch the moment** to follow the two copies. The glowing tips show their choices. Only the observer can see how much food is left. This example was chosen because the two outcomes differ.

![Time alive, gain from measuring reserves and gain from remembering contacts. Recall hurt the anchored body on slowly replenishing ground.](../results/roaming/roaming.png)

## Change the meaning of a motor command

In [training](hunger.md), meals passed a stationary body. Now each body stands on a patchwork of six materials. It measures six noisy bands at each of four tips. Opening a tip takes up to five units of food there. For the moving body it also moves the center to that tip. An anchored body stays put. All four tips report the surrounding material before any choice. Neither the amount of food left nor the outcome of sampling it is visible.

The same neural network scores each local measurement using its embedding, recalled effects and two concentrations. The body can still wait. No shared weights change during transfer. Each life starts with empty private memory.

We chose the immediate controller using fit 187101, which gained 15.92 steps from access to reserves in the moving, limited setting. The seven later fits gained 10.24, 11.25, 16.05, 6.20, 14.07, 11.88 and 12.15 steps. All tables below average those seven fits.

## When a good memory is expensive

The columns show steps alive under five interventions on the immediate controller. A fixed reading affects both reserves. Blocking recall leaves the store writable. Unstable appearances replace all signatures on every step while preserving physical effects and supply.

| Body and replenishment | Ordinary | Fixed readings | Recall blocked | Both changes | Unstable appearance |
|---|---:|---:|---:|---:|---:|
| Anchored, full | 37.88 | 26.87 | 28.27 | 18.93 | 27.80 |
| Moving, full | 36.63 | 25.11 | 28.72 | 18.17 | 28.19 |
| Anchored, 25% | 24.21 | 16.05 | 30.04 | 14.76 | 29.76 |
| Moving, 25% | 36.66 | 24.97 | 29.89 | 18.29 | 29.54 |
| Eight moving, 25% | 34.20 | 22.37 | 30.46 | 15.89 | 30.00 |

Under limited supply, recall cost anchored bodies 5.84 steps on average (2.53 to 8.74 lost). Two fits still gained time. The same recall helped every moving controller, averaging 6.77 steps gained (5.03 to 8.38). The difference between motors was 12.61 steps (7.70 to 16.97). Removing stable surface appearances had similar effects.

In the anchored body, recall reduced deaths by injury from 38.5% to 20.4% while **increasing deaths by starvation from 15.8% to 45.9%**. Opening attempts rose from .52 to .83 per live decision. Intake still fell from 1.95 to 1.92 units per decision.

[Inspect the first different choice](https://26medias.github.io/artificial-life/inspect.html?record=roaming.json&tick=4). Two bodies have just eaten from the fourth tip. Both have seven energy and eight integrity. The body with recall assigns 97.75% probability to that same tip. Its twin assigns 7.56%. The first gets 1.25 units and pays two. Its twin draws five from a different spot. The first keeps returning until it dies with full integrity.

This clip uses an extra seed and a selected example. It illustrates a possible cause. The [supply test](depletion.md) varies the replenishment rate and moves the food itself, counting how often a whole sequence of harmless meals ends in starvation.

## What else transferred?

We also used the other three policies trained in passing currents. Unfelt never received genuine reserve readings. Latent learned persistent concentrations. Grounded added targets for the two deficits. The immediate version updated its concentrations without passive retention.

| Body and replenishment | Unfelt | Latent | Grounded | Immediate |
|---|---:|---:|---:|---:|
| Anchored, full | 31.30 | 35.17 | 34.55 | 37.88 |
| Moving, full | 25.68 | 30.96 | 31.08 | 36.63 |
| Anchored, 25% | 19.62 | 19.76 | 19.83 | 24.21 |
| Moving, 25% | 25.98 | 30.83 | 30.94 | 36.66 |
| Eight moving, 25% | 26.06 | 30.23 | 30.27 | 34.20 |

Holding readings constant in the moving, limited setting cost the latent and grounded controllers .62 and 1.75 steps. Different controllers learned to rely on their readings to different degrees.

## Resource competition

The first four columns below use every starting body. The last three give rates per live decision within each fit. All use the intact immediate controller.

| Setting | Survived | Openings | Intake | Damage | Opening rate | Intake rate | Damage rate |
|---|---:|---:|---:|---:|---:|---:|---:|
| Anchored, full | 75.0% | 32.26 | 161.28 | 8.66 | .84 | 4.19 | .24 |
| Moving, full | 70.1% | 28.99 | 144.93 | 12.73 | .77 | 3.87 | .37 |
| Anchored, 25% | 33.6% | 20.22 | 47.91 | 8.65 | .83 | 1.92 | .32 |
| Moving, 25% | 70.2% | 29.27 | 91.67 | 12.75 | .78 | 2.47 | .36 |
| Eight moving, 25% | 60.0% | 27.70 | 76.96 | 12.12 | .80 | 2.22 | .36 |

Eight moving bodies shared each cell's available food. They could affect one another by depleting it. They had no direct sense of peers. The result tests competition for food. It says little about social recognition or whether the bodies learned a map. The association between an action and the location of its receptor remains built into the body.

## Reproduce

Each comparison uses four batches of 256 new worlds per fit, with matching starts across interventions. The intervals are descriptive, pointwise estimates from 32,768 paired resamples of the seven follow-up fits. The [weights](../results/hunger/policies/) are shared with the original study.

```bash
python -m alife.experiments.roaming --out results/roaming --audit
python -m tools.plot_roaming
python -m examples.record_roaming
```

The CPU audit replays the physical consequences of stored commands. Change `--audit` to `--reproduce` to regenerate those commands. The last command writes `runs/roaming-view/roaming.json` for the [inspector](https://26medias.github.io/artificial-life/inspect.html).

---

**Related experiment** · [Can remembering a safe meal lead to starvation?](depletion.md)
