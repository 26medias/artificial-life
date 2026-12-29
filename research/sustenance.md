# Can an individual learn which memory helps it stay fed?

[Artificial Life](../README.md) · [Study 97 in the research log](README.md#97--can-an-animal-learn-from-meals-which-route-memory-to-use) · [Glossary of learning](../GLOSSARY.md#learning)

> Finding one meal can leave an animal with a route it keeps repeating while its other nutrient runs out. Here the animal can change which kind of route memory it uses based on what happened to its two food reserves.

A small improvement over choosing at random. Each body had to keep two stores supplied for 768 movements. Over the second half of life, the lower store averaged **40.89%** of capacity when the body learned a preference and **40.10%** when it chose a memory uniformly. The best fixed choice kept the lower store at **44.51%**. That memory used the current sensation along with the preceding sensation and command.

[Design](sustenance-design.md) · [Try the preference experiment on a CPU](../FRAMEWORK.md#choose-a-memory-from-its-consequences) · [Individual paths](../results/sustenance/) · [Estimates](../results/sustenance/summary.json)

![Learning slightly raised reserves over uniform choice, especially on the network. Always using the arrival history kept the body better supplied across the full mixture.](../results/sustenance/sustenance.png)

## From predicting a reading to keeping a body fed

In the [forecast study](forecast-choice.md), the body explored with full stores and chose a memory once. Here each movement drains 1/16 of both stores. Entering a nutrient site refills the corresponding store. The sites never run out. The body can move with empty stores. We measured how well it stayed fed. There was no survival test.

Three private memories learn the consequences of the same actual movements. Each has 32 records. They differ in what they recognize as familiar.

- **Current** uses the current sensory code.
- **Reading** also remembers the preceding code.
- **Arrival** also remembers which movement connected them.

Every six moves, a private actor chooses which memory to use for the next six. Its feedback is the average lower store over the preceding six movements. The actor starts with equal probabilities. It has no input distinguishing situations. It can acquire a general preference within one life. The controller still chooses a motor on every step using a supplied planner. The sensory encoder is trained offline. No routes, actor weights, labels for places or information about unseen nutrients come with the newborn.

## The second half of life

The first column of numbers is the mean lower store as a percentage of capacity over moves 385–768, including zeroes. Both supplied counts the percentage of steps with **both** stores above zero. The two entry rates count all arrivals at each nutrient per 100 movements, including repeated visits.

| Choice | Lower store | Both supplied | Entries A | Entries B |
|---|---:|---:|---:|---:|
| Learn | 40.89% | 57.82% | 15.82 | 16.06 |
| Uniform memory | 40.10% | 57.03% | 15.81 | 15.85 |
| Reverse feedback | 39.18% | 55.65% | 15.71 | 15.80 |
| Current | 30.39% | 42.33% | 15.09 | 15.12 |
| Reading | 37.95% | 54.95% | 14.07 | 14.20 |
| Arrival | 44.51% | 63.30% | 15.64 | 15.70 |
| Current, 96 slots | 30.39% | 42.33% | 15.10 | 15.12 |
| Reading, 96 slots | 39.23% | 57.90% | 14.39 | 14.23 |
| Arrival, 96 slots | 46.80% | 67.71% | 16.24 | 16.05 |
| Uniform motor | 7.97% | 19.41% | 3.95 | 3.96 |

The primary gain over uniform memory selection was **0.80 percentage points** with a paired 95% interval of **[0.38, 1.21]**. Learning gained 1.71 points [1.53, 1.93] over reversing the feedback. The differences use unrounded rates. Every fit favored arrival among the fixed 32-slot choices and among the 96-slot choices when averaged over all settings. The learner trailed those choices by 3.62 [3.14, 4.05] and 5.91 [5.32, 6.52] points. The comparison at 96 holds record count equal to the total across three small memories. Key width, storage of preferences and computation differ.

In the first 96 moves, arrival controlled 33.17% of the learner's movements. In the last 96 it controlled 35.89%. The average hides differences across bodies and senses.

| Setting | Learn | Uniform | Arrival only | Used current | Used reading | Used arrival |
|---|---:|---:|---:|---:|---:|---:|
| Plane | 37.37% | 36.97% | 37.05% | 31.84% | 33.44% | 34.71% |
| Volume | 43.59% | 43.94% | 49.45% | 33.62% | 33.15% | 33.22% |
| Network | 41.72% | 39.38% | 47.04% | 28.31% | 33.78% | 37.91% |
| Distinct | 52.68% | 52.81% | 46.06% | 35.20% | 32.72% | 32.08% |
| Twelve | 45.19% | 43.82% | 45.26% | 29.84% | 35.12% | 35.03% |
| Four | 24.80% | 23.66% | 42.23% | 28.73% | 32.54% | 38.73% |

Each row averages the other factor. The first three columns give mean lower stores. The last three give the fraction of movements directed by each memory for learners, all for the second half of life. On a network, learning gained 2.34 points [1.88, 2.85] over uniform choice. In a volume the estimate was −0.35 [−0.84, 0.12]. With distinct textures, even choosing a memory uniformly kept reserves higher than any fixed choice on average. With four textures, always using arrival was much better.

## Remove only the learned preference

After movement 576, make two copies of the learner. Keep the learned preference in one and set the other's actor weights to zero. Give them matched future draws. Both copies stop preference learning, omit the pending weight update and continue to form route memories.

| Movements | Keep | Erase | Difference in points | 95% interval |
|---|---:|---:|---:|---:|
| 577–672 | 41.27% | 40.36% | 0.91 | [0.73, 1.09] |
| 673–768 | 41.52% | 40.65% | 0.87 | [0.60, 1.15] |

The advantage was positive in all twelve fits in each period. The copies begin with identical knowledge of their routes. After the first different command, they can encounter different sites. This test includes the consequences of those later differences.

## Did they find both nutrients?

After seeing the results, we checked all recorded commands for visits to the two sites. At the end of life every individual had visited at least one nutrient. Every individual that had found just one had also returned to it. Here are the percentages that **never entered the other site**, including all starting individuals in the denominator.

| Choice | Distinct | Twelve | Four | All |
|---|---:|---:|---:|---:|
| Learn | 26.39% | 3.33% | 0.09% | 9.93% |
| Uniform memory | 25.93% | 3.27% | 0.03% | 9.74% |
| Current | 45.75% | 4.49% | 0.17% | 16.80% |
| Arrival | 10.07% | 9.46% | 3.91% | 7.81% |
| Arrival, 96 slots | 15.28% | 13.54% | 4.57% | 11.13% |
| Uniform motor | 0% | 0% | 0% | 0% |

With distinct textures a simple memory can support excellent [navigation after exploration](routes.md). Here the body needed to feed from the start. It could repeatedly exploit the first useful route it found. Random movers had all found both sites by move 288, yet rarely kept both stores above zero. With four textures, almost every learner found both sites and the lower store still averaged just 24.80%. Discovering a resource and reliably reaching it again are separate problems.

This is an exploratory [analysis of the recorded paths](../tools/inspect_sustenance.py) with [separate estimates](../results/sustenance/discovery.json). The counts alone cannot establish why a given body kept returning. A test of exploration would intervene on the policy while preserving the sensory record it already has.

## Replication

Use twelve frozen encoders, 96 new worlds per body and three texture assignments per layout. The physical layout, movement wiring and disturbance draws match across branches within a body. With normal, zero and negative feedback, all choices and movements agree through the first six steps. The [independent observer](../alife/analysis/sustenance.py) recovers visits from motor commands and the physical graph. It reconstructs the stores in integer sixteenths, checks the feedback history and verifies both late branches start at the recorded position and levels. We regenerated every archive on the GPU. All commands, measurements and estimates matched.

The primary gains in percentage points in order 207101–207112 were

```text
0.17   1.48  −0.49   1.09   0.93   0.39
−0.24  0.53   2.22   1.34   1.39   0.74
```

Average all starting worlds within a setting and weight all nine settings equally. Pointwise intervals use 32,768 paired resamples of the twelve fits. Further comparisons are exploratory. Use the [repository environment](../README.md#reproduce) with `results/routes` and `results/sustenance`.

```bash
python -m unittest tests.test_sustenance
python -m alife.experiments.sustenance --out results/sustenance --audit
python -m alife.experiments.sustenance --out results/sustenance --device cuda --capture 4 --reproduce
python -m tools.inspect_sustenance --audit
python -m tools.plot_sustenance
```

---

**Related experiment** · [Can an animal learn when to leave a familiar route?](exploration.md)
