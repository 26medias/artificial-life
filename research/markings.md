# Recognizing a familiar marking in a moving crowd

[Artificial Life](../README.md) · [Study 36 in the research log](README.md#36--can-markings-tell-an-animal-which-neighbors-to-approach) · [Glossary of senses](../GLOSSARY.md#senses)

> Some neighbors can give energy on contact, others can take it. The animal sees markings and learns what has happened at each touch. Exchange the markings while everyone keeps moving to find out what the animal recognizes.

One organism meets eight mobile neighbors. It can see the nearest surface at each bearing, feel a marking during contact and sense changes inside its body. A marking begins as an independent random pattern. Its meaning depends on experience.

We let the bodies move together for 192 decisions, then swapped markings without moving anyone. Around neighbors with predictable behavior, **82.1% survived** a swap that preserved the consequence of each marking. Only **28.8% survived** a swap that reversed it. With neighbors learning their own behavior, the observer still preferred markings associated with earlier gains. That preference gave no clear survival advantage.

[Design](markings-design.md) · [Physical experiment](../alife/experiments/markings.py) · [Analysis](../alife/experiments/evaluate_markings.py) · [Measurements](../results/markings/)

![Approach to remembered neighbors, effects of surface swaps on energy and survival](../results/markings/markings.png)

## Two ways of learning in one environment

The observer is a [navigator trained earlier](approach.md) on short encounters with materials that disappeared after contact. Here, all eight neighbors persist. Their surfaces can occlude each other and the tactile signal can mix several sources of transfer. The navigator receives feedback in units of a full energy transfer. Its shared neural weights stay fixed. Private records, fast weights, working state and internal concentrations change during life.

The first comparison uses **fixed neighbors**. Four always try to give energy, four always try to take it. Each travels along a random straight heading. A successful pump has five steps of recovery. The second comparison uses **learning neighbors**. Each learns when and how to move and use its pump from the changes in its own energy reserve. They also consume stock and interact with one another. Their controllers ignore surface markings. The two populations differ in motion, resource use and regularity of transfer, so differences between the two tests have several possible causes.

The observer can neither pump nor consume stock. It can swim toward a body, turn away or remain still. Its motor has no command for following, escaping or identifying someone. The world and the observer have different information. A separate measurement records the last direction of energy exchange with each neighbor when that neighbor was the observer's only contact. These records never enter the policy.

## Present each marking alone

After free experience, show each marking on an otherwise identical approaching surface in a copy of the world. Average expected movement toward it over eight bearings. A score of 1 means direct approach, −1 means direct withdrawal. Compare responses to previously beneficial and harmful markings **within the same observer**. Only observers with at least one of each in their recorded history enter this comparison.

| Neighbors | Eligible out of 256 per fit | Last gain | Last loss | Within-observer difference |
|---|---|---:|---:|---:|
| Fixed | 196, 207, 190, 206, 195 | +.971 | −.471 | +1.442 [1.409, 1.481] |
| Learning | 60, 61, 35, 48, 39 | +.738 | −.485 | +1.223 [1.155, 1.291] |

In the fixed groups, 994 of 1,280 histories were eligible. In the learning groups, only 243 were. The two groups had similar numbers of unambiguous transfers per observer, 6.13 and 5.89. Earlier encounters depend on the paths the organisms chose. This comparison tells us how the policy responded to the features in those histories. It cannot establish what the memory was worth.

## Exchange the surfaces and resume free movement

Return to all 256 original worlds for each of five fits. After the split, actions can differ and learning continues. Swap A exchanges every marking with one from the opposite pump direction in the fixed groups. Swap B pairs bodies with the same pump direction. In the learning groups, the permutations have no assigned relationship to pump direction.

In the first experiment the observers have ample energy. Net energy per tick below is multiplied by 1,000. Erasure clears only private association records and fast weights. It preserves recent sensory frames, pending tactile input, internal concentrations and working state. In a separate survival experiment, the observer keeps its memory and starts the continuation with .165 units of energy. The final columns include everyone who began the continuation.

| Neighbors | Markings | First 64 | First 64 after erasure | Last 64 | Full 256 | Ticks alive | Survival |
|---|---|---:|---:|---:|---:|---:|---:|
| Fixed | Unchanged | +.058 | −.475 | +.251 | +.159 | 237.5 | 82.4% |
| Fixed | B | +.066 | −.481 | +.185 | +.156 | 236.5 | 82.1% |
| Fixed | A | −1.315 | −.518 | −.260 | −.686 | 154.4 | 28.8% |
| Learning | Unchanged | −.909 | −1.074 | −.727 | −.808 | 198.9 | 39.3% |
| Learning | B | −.960 | −1.092 | −.774 | −.846 | 193.1 | 37.5% |
| Learning | A | −.982 | −1.121 | −.763 | −.841 | 195.0 | 39.5% |

For the fixed neighbors the primary early difference, B minus A, was +1.381 [1.306, 1.488]. Erasure reduced this difference to +.037 [−.018, +.078]. The change in the gap was +1.344 [1.247, 1.445]. The survival difference was +53.28 percentage points [47.66, 58.91]. Swapping among like neighbors alone moved survival by less than one point on average.

This was more specific than simply avoiding contact. During those first 64 decisions, the observer made contact on 14.36% of steps with B and 13.48% with A. Beneficial transfers fell from 2.24% to .96% of steps while harmful transfers rose from .97% to 2.38%. The wrong markings sent the observer toward costly encounters.

For the learning neighbors the planned early difference, unchanged minus A, was +.072 [.024, .113]. Erasing the records left a gap of +.046 [.018, .073]. The difference for unchanged minus B was +.051 [−.022, .123] with memory intact. The observer remained in energy deficit. It lived 3.94 ticks longer on average with unchanged markings than with A, while the difference in final survival was −.16 percentage points [−1.48, +.86]. Time alive and the final census answer different questions.

These are descriptive 95% percentile intervals from 32,768 paired resamples of five training indices, conditional on the shared starting worlds. The organism used a remembered sensory feature. Nothing here tests the ability to track identity through a disguise, infer intent or feel a subjective emotion. The fixed pump directions were programmed. The alternative pump policies were learned during life. No population evolved in this comparison.

## Reproduce

Use the [CPU environment](../FRAMEWORK.md) and the [archived navigation networks](../results/navigation/policies/).

```bash
python -m unittest tests.test_markings
python -m alife.experiments.evaluate_markings --out runs/markings
python -m alife.experiments.evaluate_markings --out results/markings --audit
python -m tools.plot_markings --root runs/markings
```

The audit checks the 2,560 initial histories, 23,040 continuations, rates, energy accounts, survival records, network hashes and the paired summary. The [per-fit records](../results/markings/summary.json) include all five fits in seed order. Plotting requires NumPy and Matplotlib.

---

**Related experiment** · [Does an inviting disguise work in a crowd?](crowd.md)
