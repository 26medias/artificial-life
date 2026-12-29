# When can a useful memory lead to starvation?

[Artificial Life](../README.md) · [Study 81 in the research log](README.md#81--can-remembering-a-safe-meal-lead-to-starvation) · [Glossary of brains and memory](../GLOSSARY.md#brains-and-memory)

> A safe food can still run out. We can slow down how fast a patch refills and watch whether a stationary animal keeps feeding at the same spot. Hunger and injury are separate causes of death here.

**At a quarter replenishment, 36.83% of anchored bodies starved at the end of a run of harmless meals from one cell.** With recall blocked, the figure was 0.10%. When the body moved to each meal, it was 0.42% with recall. Moving the food beneath the stationary body eliminated this kind of death at the same replenishment rate.

[Try two speeds of regrowth](https://26medias.github.io/artificial-life/bloom.html) · [Study design](depletion-design.md) · [Paired example](https://26medias.github.io/artificial-life/inspect.html?record=roaming.json&tick=4) · [Experiment](../alife/experiments/depletion.py) · [48 decisions](../results/depletion/summary.json) · [192 decisions](../results/depletion/extended/summary.json)

![Recall changes from a liability to an advantage as replenishment increases for a stationary body. Moving and transported settings change much less. Starvation during repeated harmless meals falls to zero at maintenance.](../results/depletion/depletion.png)

## Two ways to move away from an empty patch

An [earlier transfer](roaming.md) showed that a body could remember which materials were safe to eat even as it exhausted the food beneath its tips. The body can measure the material and its own reserves. It has no sensor for the stock in a cell. We varied the fraction of missing stock that returns after each decision, moved the body to each opened tip or shifted the food by one cell while keeping the materials in place. A matched control kept writing contacts but could never read them. Choices had to match across supply conditions until the first difference in intake.

Time alive below counts decisions survived out of 48, averaged over six follow-up fits. Gain is the difference from blocking recall. Only one body feeds in each world.

| What moves | Food restored | With recall | Blocked | Gain |
|---|---:|---:|---:|---:|
| Neither | 25% | 25.10 | 30.58 | −5.48 |
| Neither | 50% | 37.55 | 30.06 | +7.49 |
| Body | 25% | 36.41 | 30.21 | +6.20 |
| Body | 50% | 36.56 | 30.07 | +6.48 |
| Food | 25% | 37.59 | 29.36 | +8.23 |
| Food | 50% | 37.55 | 29.40 | +8.16 |

Increasing supply changed the gain from recall by 12.97 steps for the anchored body and .28 for the moving body. The **difference of 12.69 steps** (95% interval 8.15 to 17.06) was positive for all six fits. With food in motion the same contrast was −.06 (−.26 to .15). Two fits that informed the question gave 1.46 and 17.59 steps on stationary ground and are excluded from the estimate.

## Less damage, more hunger

At 25% replenishment, the anchored body with recall took 9.22 units of damage, compared with 24.39 with recall blocked. It tried to feed more often but obtained less food. A full meal takes five units. Returning immediately after emptying a cell gives only 1.25. The body spends two each step.

| Anchored at 25% | Attempts | Intake | Starved | Died from injury | Survived | Four harmless meals in a row from one cell |
|---|---:|---:|---:|---:|---:|---:|
| With recall | 21.03 | 50.83 | 42.33% | 21.55% | 36.12% | 70.44% |
| Blocked | 16.36 | 61.40 | 14.88% | 37.27% | 47.85% | 5.37% |

All percentages use every starting body. The last column includes survivors. The opening result counts only those whose final meal completed a run of at least four, including the fatal meal. A moving body can visit the same cell with different commands. At 25%, none died on a run of four identical harmless **commands** while moving, even though some died on a run at the same **cell**.

## A short life can hide a deficit

We extended the same trajectories to 192 decisions and checked the entire 48-step prefix. At 37.5%, returning to one cell gives 1.875 per step. At 40% it gives exactly two. Just above that, it gives 2.125. These results use the five fits still unseen when we decided to extend the trials.

| Restored | Anchored with recall | Blocked | Survived with recall | Starved at the end of a harmless run with recall |
|---|---:|---:|---:|---:|
| 37.5% | 109.61 | 86.45 | 45.45% | 23.32% |
| 40% | 138.15 | 85.85 | 68.75% | 0% |
| 42.5% | 138.35 | 84.65 | 68.77% | 0% |

Even at 40%, 3.79% starved in other circumstances. A missed meal can still be fatal. Recall remained useful on average at 37.5% despite the deaths. Increasing from 25% to 50% again improved the benefit of recall more for the anchored body than for the moving one, by 65.78 steps (41.78 to 88.99). The three development fits gave −3.73, 87.16 and 94.01.

These supply and movement changes test a physical explanation for the cost of recall. They do not establish that the controller knows how much food remains or that it can learn to space out its visits. The [next experiment](motor-history.md) gives each body a way to adjust how often it repeats a command.

## Reproduce

Each fit uses the same four batches of 256 worlds across conditions. Intervals use 32,768 paired resamples of whole fits, conditional on those worlds. The extension observes the same individuals for longer. All controllers use the [immediate weights](../results/hunger/policies/) unchanged.

```bash
python -m alife.experiments.depletion --out results/depletion --audit
python -m alife.experiments.depletion --out results/depletion --extend --audit
python -m tools.plot_depletion
```

The audits replay stored actions and check physical trajectories and summaries. Use `--reproduce` in place of `--audit` to regenerate the choices as well.

---

**Related experiment** · [Can an animal learn to break a feeding habit?](motor-history.md)
