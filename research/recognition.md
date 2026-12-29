# Selection changed which experiences counted as familiar

[Artificial Life](../README.md) · [Study 24 in the research log](README.md#24--can-evolution-change-what-looks-familiar) · [Glossary of evolution](../GLOSSARY.md#evolution)

> How close must two sightings be to count as the same thing? In these populations the matching rule can change at birth. Each child still has to build its own collection of experiences.

We gave organisms one inherited number that affects which sensory readings retrieve the same memory. They competed for finite resources, reproduced, aged and died. In a persistent landscape, populations shifted toward more selective recognition. When every material changed at each tick, the average stayed near the starting value.

The difference mattered in new individuals with empty memories. In a stable test environment, genes from stable populations gave a **9.55 tick** advantage over genes from rapidly changing populations. In a rapidly changing environment, the advantage reversed to **2.28 ticks**. The latter group performed about as well as the founders.

![Changes in inherited offset, population survival and lifespan in a common environment](../results/recognition/selection.png)

[Design](recognition-design.md) · [Population model](../alife/experiments/recognition.py) · [Isolated offspring](../alife/experiments/evaluate_recognition.py) · [Measurements](../results/recognition/gardens/summary.json)

## What was inherited?

In the [memory exchange study](addressing.md), subtracting the response to zero from a sensory encoding greatly reduced the tendency of an unfamiliar surface to recall an unrelated contact. Let *z(x)* be the trained encoding of the current receptor measurements. Here the memory uses the direction of

**z(x) − z(0) + g z(0)**

for both lookup and storage. When *g* is one the ordinary address is restored. At zero the shared offset vanishes. Each individual also carries an independent marker with the same mutation law. Both start with a population mean of .625 and can vary from zero to 1.25. A parent passes both values with additive mutation. The organism inherits no private associations or outcomes. The rest of the network is shared within each experiment and fixed after [offline training](appraisal.md) with constant regulatory concentrations.

We made it possible for recognition to vary. There was no reward for distinguishing two surfaces or for choosing a particular value of *g*. The organism samples its local surroundings, chooses whether and where to open, and receives a consequence based on the available mass. Simultaneous claims divide the stock. An individual that accumulates enough energy can give some of it to a newborn if space permits. The number of copies of an inherited value can change through successful births, deaths and mutation.

The study comprises seven independent blocks, each pairing a training seed with a habitat seed. Each block contains 64 populations of 16 founders in each of 20 conditions, for 8,960 populations with overlapping generations. The pilot used a different controller and habitat. All results below give equal weight to each block. Within a block, each world contributes equally to the trait means regardless of its population size.

## What persisted?

A replacement redraws the mark and its consequence. It leaves the depleted stock in place. Under zero replacement, every material keeps its effect. With full replacement, no mark survives to the next tick. New effects depend on the local region and a hidden state that can change each tick. Neither is available directly to an organism.

For each population we saved both the census at tick 640 and the last nonempty cohort. The latter includes the final living individuals **before** an extinction. A population still alive at 640 has the same cohort in both. The final column conditions on persistence within each block and then averages blocks with survivors.

| Planar walker cost | Replacement | Persisted | Bodies at 640 | Last tick occupied | Size then | Offset then | Offset in survivors |
|---|---:|---:|---:|---:|---:|---:|---:|
| Low | 0 | 1.000 | 16.00 | 640.0 | 16.00 | .269 | .269 |
| Low | .10 | .993 | 15.88 | 636.5 | 15.92 | .248 | .245 |
| Low | .25 | .998 | 15.86 | 639.3 | 15.87 | .246 | .245 |
| Low | .50 | .975 | 14.73 | 632.6 | 14.76 | .428 | .425 |
| Low | 1 | .848 | 11.55 | 602.7 | 11.71 | .639 | .657 |
| High | 0 | 1.000 | 16.00 | 640.0 | 16.00 | .253 | .253 |
| High | .10 | .993 | 15.33 | 638.5 | 15.33 | .214 | .211 |
| High | .25 | .734 | 8.48 | 562.7 | 8.77 | .312 | .246 |
| High | .50 | .105 | .70 | 307.8 | 1.65 | .531 | .343 |
| High | 1 | .018 | .06 | 215.9 | 1.10 | .623 | .718 |

The response to replacement was nonlinear. Offset also fell at modest turnover. With high costs and complete turnover only eight of 448 populations persisted, spread over five blocks. Their offset has a different interpretation from the earlier values found in the archived population records. The low-cost comparison was chosen to reduce this problem.

At intermediate costs persistence fell from 100% to 45.3% between the two endpoints. Low-cost rooted populations fell from 99.6% to 3.6%, and graph populations from 100% to 49.1%. Archived offset rose from .482 to .622 in the rooted bodies and from .376 to .666 on the graph. These are transfer diagnostics. The high extinction rates limit conclusions about the living populations.

## Separate the inherited effect from drift

The main comparison subtracts stable from rapid turnover in the low-cost walkers. The offset difference was +.370 [.340, .402]. The neutral marker moved by −.002 [−.046, .036]. When all individuals used the midpoint offset regardless of the gene they carried, the inherited difference was +.016 [−.013, .044]. The difference relative to that unexpressed control was +.354 [.309, .403]. Intervals here and below are descriptive 95% percentiles from 32,768 paired resamples of the seven blocks.

We also accounted for the change in each world's mean at every step up to its last occupied cohort. Relative to the previous mean, add successful parents' deviations, subtract the deviations of those that died and add each newborn's difference from its parent. Divide by the new number alive. These terms include random demographic variation. They need not be independent causes.

| Replacement | Initial | Parent contribution | Mortality contribution | Mutation contribution | Last mean |
|---|---:|---:|---:|---:|---:|
| None | .625 | −.122 | −.247 | +.012 | .269 |
| Complete | .625 | −.029 | +.046 | −.003 | .639 |

In persistent habitats the largest downward term came from deaths. The effect at full turnover was mainly a lack of that downward change. A rapid environment did not produce a large increase above the founders.

## Grow new individuals from the archived genes

For each low-cost endpoint we sampled eight genomes per archived cohort with replacement. We put them in new worlds with no rivals, empty memory, no reproduction and identical intermediate costs. The same test worlds were used for both sources and a sample from the founder distribution. This gave 3,584 lives per cell of the table, each lasting at most 96 ticks. Intake is the proportion of living ticks with a request. Net is benefit minus harm per tick alive before costs.

| Source | Test habitat | Ticks alive | Alive at 96 | Intake | Net |
|---|---|---:|---:|---:|---:|
| Founders | Stable | 65.58 | .582 | .970 | .319 |
| Stable | Stable | 75.01 | .752 | .997 | .375 |
| Rapid | Stable | 65.46 | .577 | .969 | .316 |
| Founders | Rapid | 43.37 | .162 | .935 | .039 |
| Stable | Rapid | 40.68 | .129 | .993 | .030 |
| Rapid | Rapid | 42.95 | .155 | .934 | .035 |

Each row below gives a paired difference between rapid and stable origins. The first three columns concern the source populations. The next two measure life duration after transfer. The final column is the difference between these two duration effects.

| Fit | Offset | Marker | Unexpressed | Stable test | Rapid test | Interaction |
|---|---:|---:|---:|---:|---:|---:|
| 108011 | .420 | −.080 | −.036 | −12.23 | +1.83 | +14.05 |
| 108029 | .384 | −.007 | −.015 | −11.52 | +.96 | +12.48 |
| 108047 | .351 | +.044 | +.065 | −7.57 | +3.69 | +11.26 |
| 108061 | .316 | −.090 | +.039 | −6.47 | +.06 | +6.52 |
| 108079 | .324 | +.047 | +.036 | −8.80 | +2.88 | +11.69 |
| 108089 | .436 | +.041 | +.051 | −10.09 | +3.76 | +13.86 |
| 108107 | .359 | +.032 | −.031 | −10.16 | +2.76 | +12.91 |
| Mean | .370 | −.002 | .016 | −9.55 | +2.28 | +11.82 |

The intervals were [−10.93, −8.13] ticks in the stable test, [1.25, 3.20] in the rapid test and [9.88, 13.27] for the interaction. As an exploratory check, we restricted the comparison to the 380 paired source worlds in which **both** populations still lived at tick 640. The corresponding means became −10.10 and +2.49 ticks, again averaging the seven blocks equally. Conditioning on survival selects a subset, so the main analysis retains every archive.

The study supports selection on a parameter that changes the use of personal experience. It does not establish spontaneous evolution of a memory system. The encoder, four-entry store, recognition mechanism, inheritance law and motor interface were supplied. Only one functional scalar varied genetically. Testing multiple competing cognitive mechanisms and letting sensory processing itself evolve would make this a harder question.

## Reproduce

```bash
python -m alife.experiments.evaluate_recognition --out results/recognition/gardens --audit
python -m alife.experiments.recognition --resume
python -m alife.experiments.evaluate_recognition --root runs/recognition --resume
python -m pip install -r requirements-figures.txt
python -m tools.plot_recognition
```

The first command checks the [population histories](../results/recognition/) and [isolated offspring](../results/recognition/gardens/) together. It verifies the population balance, change decomposition, matched gene draws, outcomes and all reported estimates. The next two run the population and transfer tests on CPU in `runs/` using [archived weights](../results/appraisal/policies/).

---

**Related experiment** · [Is memory worth the energy it costs?](capacity.md)
