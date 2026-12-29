# Can individual selection favor trying a costly alternative?

[Artificial Life](../README.md) · [Study 71 in the research log](README.md#71--can-evolution-favor-trying-a-poor-option-again) · [Glossary of evolution](../GLOSSARY.md#evolution)

> One feeding filter is dependable. The other might become much better without warning. Trying it can cost a meal. This world lets us ask whether that gamble becomes more common after many generations of selection for food intake.

**Yes, when the payoff could improve without warning.** After 2,000 generations in that environment, newborns tried a previously poor filter within twelve decisions in **92.30%** of tests. In populations where the yield stayed fixed for life, the figure was **28.79%**. The difference held in all 64 paired populations.

The original, unselected founders tried the filter even more often. What distinguished the successful descendants was how much they changed their behavior after a good meal.

[Design](prospecting-design.md) · [All newborns](../results/prospecting/cohorts/) · [Paired tests](../results/prospecting/evaluation/) · [Choice circuit](../alife/neural/choices.py) · [Build an organism](../FRAMEWORK.md#give-each-body-its-own-rule-for-choosing-a-motor)

![The chance of trying the alternative, its subsequent use, and the food cost and benefit in all 64 populations per condition](../results/prospecting/prospecting.png)

## The cost of finding out

A stationary body senses two concentrations at each of eight ports. It can engage one of two filters. Each opens the port with the highest concentration for its band. One filter gives a reliable yield. The other can be poor or rich. Their identities vary between lives. A local measurement of the flow cannot tell the body that the yield has changed.

The body inherits 33 parameters of a small recurrent circuit. Each filter has four units of working memory. The same circuit runs at each filter and receives only the previous meal and a bit for whether this filter was used. Each body samples a choice from the two scores. A newborn starts with zero activity. There is no exploration bonus, age input, prescribed switching rate or gradient training.

We started 64 populations of 256 individuals under each of four schedules. A parent’s chance of leaving offspring was proportional to its total intake over 64 decisions, except under drift. Newborns copied a single parent’s circuit with mutations. The [population records](../results/prospecting/cohorts/) keep every hundred generations and the final newborns, including poor performers.

| Selection history | What the alternative did | Mean food in first 100 generations | Mean food in final 100 |
|---|---|---:|---:|
| Rise | Improved in 75% of lives, otherwise stayed poor | 67.83 | 82.83 |
| Fixed | Rich throughout 37.5% of lives, otherwise poor | 69.72 | 88.87 |
| Fall | Worsened in 75% of lives, otherwise stayed poor | 68.53 | 85.95 |
| Drift | As in rise, with equal chances of parenthood | 64.63 | 64.28 |

All schedules gave the same expected fraction of rich decisions. A fall can reveal itself in a shrinking meal. A rise can go unnoticed for the rest of a life if the body sticks to the reliable filter. The histories are tested below on the same new flows.

## Before and after the first sample

Give each body 32 decisions with a poor alternative. Make an exact copy. In one world the yield rises. In the other it stays low. The food, choices and choice probabilities agreed until the first meal that could reveal the change. At that meal the choice and its probability still agreed.

| Source of weights | Tried within 12 decisions | Used in last 8 after rise | Food if still poor | Food if improved | Food if rich from birth |
|---|---:|---:|---:|---:|---:|
| Rise | 92.30% | 92.25% | 54.50 | 92.38 | 136.32 |
| Fixed | 28.79% | 33.98% | 61.07 | 73.25 | 135.68 |
| Fall | 41.94% | 52.33% | 60.21 | 78.27 | 134.01 |
| Drift | 93.29% | 47.94% | 40.02 | 72.31 | 104.58 |
| Original founders | 97.80% | 48.98% | 40.34 | 72.69 | 104.89 |

The primary rise minus fixed difference was **63.50 percentage points** [58.38, 68.30]. It cost the rise descendants **6.57** units of food [5.97, 7.18] over the entire life when the poor filter stayed poor. They gained **19.13** [17.36, 20.79] when it improved. All 64 population pairs had both a cost and a gain.

The trial count includes bodies already using the alternative. The rise descendants preferred the reliable filter in the preceding eight decisions 92.69% of the time, but only 13.99% used it exclusively. As a descriptive check, among those exclusive users, 27,112 of 36,686 rise lives (73.90%) tried the other filter within twelve decisions. For fixed descendants this was 23,966 of 194,704 (12.31%). These subgroups depend on previous choices. They do not preserve the original matching.

## Did the meal change the next decision?

Force the alternative once on decision 33 in both worlds. Release control after that meal. A second test replays the entire poor-world choice sequence in the improved world. Because the body cannot change the flow, this gives the exact intake it would receive if it kept sensing poor meals despite actually receiving rich ones.

| Source | Repeat after poor meal | Repeat after rich meal | Food gained by acting on new feedback | Cost of trials if still poor |
|---|---:|---:|---:|---:|
| Rise | 10.53% | 72.08% | +23.26 | 5.76 |
| Fixed | 6.88% | 32.55% | +7.86 | 1.70 |
| Fall | 15.47% | 59.05% | +12.28 | 2.28 |
| Drift | 44.38% | 46.87% | −1.16 | 13.18 |
| Original founders | 49.94% | 50.03% | −.55 | 12.96 |

The last two columns cover the second half only. The cost compares actual meals with those available from always using the reliable filter in that same flow. The benefit compares ordinary choices with replay. Rise descendants gained **23.26** units [22.96, 23.56] by reacting to new feedback, on top of the benefit of sometimes picking a newly rich option by chance.

## Does the timing matter away from the midpoint?

The exact midpoint was used only in evaluation. During evolution changes could happen after any of 12 through 52 decisions. On fresh draws from those schedules, each selected population type did best on its own timing law.

| Source | Rising worlds | Fixed worlds | Falling worlds |
|---|---:|---:|---:|
| Rise | **83.03** | 85.33 | 82.44 |
| Fixed | 70.76 | **89.16** | 80.87 |
| Fall | 74.25 | 88.03 | **86.17** |

All 64 populations in each treatment traced back to a single original family per population by the end, even under drift. Later variation arose through mutation. Counting relatives as independent evidence would exaggerate precision.

| Evolution block | Rise trial rate | Fixed trial rate | Fall trial rate | Food from feedback, rise | Food from feedback, fixed |
|---|---:|---:|---:|---:|---:|
| 180101 | 92.59% | 34.35% | 44.47% | 23.56 | 9.52 |
| 180102 | 92.56% | 26.16% | 38.27% | 23.37 | 6.78 |
| 180103 | 91.03% | 35.04% | 46.05% | 22.52 | 9.72 |
| 180104 | 93.00% | 19.63% | 38.96% | 23.60 | 5.41 |

Each source had 16,384 individuals tested on 16 fresh flows per individual. The [intervals](../results/prospecting/evaluation/summary.json) use 32,768 paired resamples of the 64 whole populations. The assigned yield is invisible before use. This experiment shows how selection can preserve costly sampling and favor using the result. It leaves open whether the circuit represents uncertainty, forecasts a change or follows a stochastic habit. A [transfer test](mobile-trials.md) gives the exact same circuits a moving body that can alter its food supply.

## Reproduce

Audit the saved cohorts, source identities, population estimates and comparisons on CPU.

```bash
python -m alife.experiments.prospecting --out results/prospecting/cohorts --audit
python -m alife.experiments.evaluate_prospecting --root results/prospecting/cohorts --out results/prospecting/evaluation --audit
python -m unittest tests.test_prospecting tests.test_evaluate_prospecting
python -m tools.plot_prospecting
```

To start from random neural weights and repeat all lifetimes in `runs/` use the same two modules in order.

```bash
python -m alife.experiments.prospecting --device cuda --capture 16
python -m alife.experiments.evaluate_prospecting --device cuda --capture 16
```

To compare each rerun with the published archives, use the first two commands with `--device cuda --capture 16 --reproduce` in place of `--audit`. The archived runs used PyTorch 2.7.1 with CUDA 12.6. Other backends can change which individuals leave offspring.

---

**Related experiment** · [Could a stationary feeder teach a moving animal to explore?](mobile-trials.md)
