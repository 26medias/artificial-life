# When two visitors return, which one reaches a creature first?

[Artificial Life](../README.md) · [Study 107 in the research log](README.md#107--does-a-creature-recognize-who-fed-it) · [Glossary of senses](../GLOSSARY.md#senses)

> Two visitors return to a simulated animal. One fed it. The other hurt it. We can exchange what the visitors look like while preserving who moves where and what each one does on contact. That gives recognition a test a single pursuit cannot provide.

**In 77.85% of returns the visitor that gave a meal reached the vulnerable creature first.** The one that caused an injury got there first in 15.09%. Both missed in 7.07%. With the visitors' appearances exchanged the original feeder arrived first just 15.01% of the time.

[Design and development result](visitors-design.md) · [All commands and contact times by step](../results/visitors/) · [Use these brains in a game](../HOSTING.md) · [Visit a population](https://26medias.github.io/artificial-life/nursery.html)

When you’re the **only** visitor, will the animal approach you after a sting? [Change how hungry it is](https://26medias.github.io/artificial-life/vivarium.html?firefly=Pip) or [see the results across seven brains](firefly.md).

![Six controllers favored the previously feeding surface. One did the reverse. The effect disappears with two identical appearances and reverses after a swap of either appearances or memories.](../results/visitors/visitors.png)

## How we tested a player's influence

A host steers two visitors. The creature sees a continuous scene through 64 rays with six measurements per ray. At contact it can feel the surface and sense what happened to its body. It never receives a player number, relationship status or instructions about whom to approach.

Each of the eight [visual controllers](risk.md) learned earlier to manage two needs. During training every object supplied food. Some also caused injury. We froze the weights and introduced a new consequence here. A visitor can **hurt without feeding**. The only way to learn which visitor did what is through experience in the current life.

Give each visitor a different spectrum. Let one feed the creature and the other injure it, eight steps apart, in random order. Hold the creature still, restore both reserves after each encounter and keep every sensory consequence and private state. Wait seven decisions after the second touch. Then let both visitors return from opposite directions, on a new axis, at identical speed. The creature moves freely. A paired copy has experienced the same sights, touches and waits, but with opposite consequences for the two visitors. Both now see the same scene and have the same reserves.

Measure the first contact along each continuous movement through step eight. The **score** is the percentage of returns where the feeder arrives first minus the percentage where the injurer arrives first. Both misses and simultaneous first contacts count in the denominator. We observed no exact ties in the main condition. The feeder and injurer always refer to the original histories, including after changes to appearance or memory.

## All seven follow-up brains

The main test uses straight approaches and a body with low integrity and full energy. Its first contact can result from steering toward one visitor or steering away from the other. The last column changes only the body's current needs to low energy and full integrity.

| Fit | Feeder first | Injurer first | Miss | Vulnerable score, points | Hungry score, points |
|---|---:|---:|---:|---:|---:|
| 197017 | 96.63% | 1.07% | 2.29% | +95.56 | +99.71 |
| 197029 | 95.36% | 4.39% | 0.24% | +90.97 | +94.34 |
| 197037 | 73.58% | 22.80% | 3.61% | +50.78 | +100 |
| 197049 | 81.93% | 9.47% | 8.59% | +72.46 | +100 |
| 197061 | 34.47% | 42.97% | 22.56% | −8.50 | +96.09 |
| 197071 | 98.68% | 1.07% | 0.24% | +97.61 | +100 |
| 197079 | 64.26% | 23.83% | 11.91% | +40.43 | +99.71 |
| **Mean** | **77.85%** | **15.09%** | **7.07%** | **+62.76** | **+98.55** |

The primary mean was **+62.76 points** with a descriptive 95% interval of **[34.87, 86.83]**. When we reversed the roles in each pair, the physical visitor making first contact changed in 65.99% of pairs. In 63.39% of pairs both copies met their feeder first. In 2.59% both met their injurer first. The corresponding figures when both visitors looked identical were 11.09% and 11.45%. Changing one's movements because of earlier experience can coexist with an inability to tell visitors apart.

## What carries over?

The following are secondary comparisons. Each uses the same 1,024 pairs per brain. All use straight approaches except the last. The pointwise intervals apply to the vulnerable score.

| Test | Vulnerable score, points | Hungry score, points |
|---|---:|---:|
| Keep appearances | +62.76 [34.87, 86.83] | +98.55 |
| Change each toward a new spectrum, .95 cosine | +40.65 [13.05, 66.88] | +95.79 |
| Retain .80 cosine | +0.89 [−0.71, 2.69] | +6.28 |
| Two unfamiliar spectra | +0.08 [−0.11, 0.27] | −0.09 |
| Identical appearances throughout | −0.20 [−1.98, 1.89] | +0.38 |
| Exchange appearances on return | −63.60 [−87.65, −35.23] | −98.24 |
| Block recall on return | +0.03 [−0.20, 0.25] | +0.04 |
| Give food with the earlier injury | +70.02 [47.96, 88.71] | +97.73 |
| Both visitors steer toward the moving body | +63.59 [33.78, 88.63] | +98.41 |

Exchanging just the two outcomes in memory reversed the vulnerable score to **−62.70 points** [−86.88, −34.79]. Blocking recall reduced the original score by 62.73 [34.79, 86.89] points. Swapping host identifiers, which never enter the sensor data, preserved every command and contact. These results locate the behavior in the use of a visual association. The controller stores a clean tactile key and retrieves it by a designed similarity rule. Its steering response to the retrieved outcome is trained.

## Did the exception seek out the visitor that hurt it?

Fit 197061 had also responded unusually in an [earlier single-object test](risk.md). We added [a diagnostic](visitors-design.md#after-the-follow-up) after seeing the result above. Measure movement along the direction toward the original feeder over the first three steps, before any possible contact. A value of +1 means full speed toward the feeder, −1 full speed away. Then omit one of the two visitors on return only. For these lone approaches measure movement toward the **remaining** visitor and whether it reaches the creature by step eight.

| Vulnerable body | Both present, toward feeder | Feeder alone, toward | Injurer alone, toward | Feeder alone, contact | Injurer alone, contact |
|---|---:|---:|---:|---:|---:|
| 197017 | +.682 | +.707 | −.669 | 98.93% | 2.54% |
| 197029 | +.259 | +.090 | −.820 | 99.71% | 0.20% |
| 197037 | +.281 | +.119 | −.846 | 95.95% | 0% |
| 197049 | +.319 | −.071 | −.866 | 89.94% | 0% |
| 197061 | −.031 | −.646 | −.908 | 31.01% | 0% |
| 197071 | +.667 | +.571 | −.847 | 99.76% | 0% |
| 197079 | +.307 | +.123 | −.800 | 81.05% | 0.24% |
| **Mean** | **+.355** | **+.127** | **−.822** | **85.19%** | **0.43%** |
| Block recall, mean | +.000 | −.611 | −.611 | 20.01% | 20.04% |

**The exceptional controller initially moved away from both lone visitors.** It avoided every lone return by the injurer. With both present, its mean initial displacement was small. A further check on the individual commands showed why. The mean absolute component along the visitor axis was .668. In **83.54%** of returns at least one of the first three movements pointed toward each side. Opposite movements largely canceled out. This was the most frequent reversal among the seven follow-ups, which ranged from 19.14% to 83.54%.

Its negative score persisted when both visitors tracked the moving body (−12.50 points), and changed sign when the earlier injury also supplied food (+13.82 points). The two-visitor score alone would have given a misleading picture of a preference. The measurements leave open how the network combines conflicting directions.

Even initial movement can mislead. With low energy the seven brains initially steered away from a lone injurer (−.697) yet **73.10%** made contact. A visitor is twice as fast as the body. A game host should measure how a creature moves and what happens to it separately.

## Scope and reproduction

The first encounters, spectrally distinct visitors, memory rule, body and possible movements are designed. The controller learned before the test. Each association formed within a life. Nothing evolved here. These results support using perceptible consequences to drive different reactions to a player. They do not demonstrate recognition through a disguise, understanding of intentions, lasting trust or resemblance to a particular animal. The browser world has other surfaces, reproduction, competition and a steerable visitor. It is outside the sample.

Use 197011 for [development only](visitors-design.md#development-result). Average both assignments in each situation, then all 1,024 situations within each fit and finally the seven follow-ups equally. This gives 14,336 returns per test, with seven independent fits. The intervals resample those fits 32,768 times with replacement. No intervals correct for multiple comparisons. The post hoc movement table reuses these fits. All calculations use unrounded measurements.

The [audit](../alife/analysis/visitors.py) reconstructs first contacts in double precision from commands, start positions and trajectories. It uses distances along and across each relative path. The host solves a quadratic. Both the paired and [single-visitor](../tools/inspect_visitors.py) archives passed the geometric checks and a second execution on the original GPU.

```bash
python -m unittest tests.test_visitors
python -m alife.experiments.visitors --out results/visitors --audit
python -m tools.inspect_visitors --audit
python -m tools.plot_visitors
```

For fresh commands, run the next two lines with the published [weights](../results/risk/policies/). Use `--device cpu` for a CPU run. For exact replay on the original stack change both directories to `results/visitors` and append `--reproduce` to both lines.

```bash
python -m alife.experiments.visitors --out runs/visitors --device cuda
python -m tools.inspect_visitors --root runs/visitors --device cuda
```

---

**Related experiment** · [Which memory tells a creature to dodge?](recall.md)
