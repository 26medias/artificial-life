# A regulator trained in solitary lives spread in a shared habitat

[Artificial Life](../README.md) · [Study 29 in the research log](README.md#29--would-the-ability-to-adjust-forgetting-spread) · [Glossary of evolution](../GLOSSARY.md#evolution)

> Suppose a brain already has a way to adjust how quickly an animal forgets. Here a child can inherit access to it. We ask both whether a population lasts and whether the ability spreads when families compete.

When the motor could reverse without warning, **1,011 of 1,024** populations were still occupied at tick 1,536 if everyone used learned retention. With a fixed 99% retention, **913 of 1,024** remained. In mixed populations the regulated lineage also gained a numerical advantage. The result depended on which fixed learner it faced.

[Population design](gate-selection-design.md) · [Individual training and timing controls](consolidation.md) · [Archived cohorts](../results/gate-selection/) · [Analysis](../alife/experiments/gate_selection.py)

![Mixed populations, final counts for eight independent fits, and pure populations under a stable or changing motor](../results/gate-selection/populations.png)

## What passed from parent to offspring?

Each founder received one binary trait. It decided whether the output of a trained neural circuit actually controlled retention of the body's learned movement and value weights. With expression off, a constant replaced that output on every update. The rest of the circuit ran identically. Every child inherited its parent's switch without mutation. Newborns started with a new motor angle and empty sensory history, internal concentrations, private weights and learning traces.

The shared weights came from the [solitary experiment](consolidation.md). They stayed fixed throughout this one. The experiment supplies the regulator and charges no extra metabolic cost for using it. Selection can change its frequency. There is no claim that evolution built the underlying network.

Twelve bodies competed for replenishing stock. Every move cost energy. Running out of reserve or reaching a sampled age limit of 288–480 ticks ended a life. Parents needed sufficient reserve, maturity and a vacant slot. A successful birth transferred 1.65 energy to the newborn. Half the settings kept the motor stable. The others gave each body a 1/128 chance of a half-turn per tick. No accident indicator reached the controller.

## Does the regulated lineage win in direct competition?

In a shared field, six founders used the regulated output and six used a constant. Each comparison ran twice with the allocation reversed. We counted the living bodies of regulated ancestry **minus** those with fixed retention at tick 1,536. Extinct worlds contributed zero. A result of +6 means six more living carriers of the regulator on average, in a world with space for twelve.

| Regulator and opponent | Stable | Reverses with probability 1/128 |
|---|---:|---:|
| Leaky against .99 | +7.53 [7.28, 7.76] | +6.79 [6.47, 7.12] |
| Leaky against .997 | +2.56 [2.18, 2.91] | +5.43 [5.16, 5.74] |
| Direct against .99 | +7.49 [7.22, 7.76] | +6.71 [6.18, 7.10] |

All eight fits favored the leaky regulator against .99 in both settings. Its mean margin was actually **smaller** with reversals, by .73 bodies [.21, 1.26]. Both lineages can suffer when worlds become less hospitable. Against a stronger stable competitor, .997, the larger advantage was in changing worlds.

With ordinary feedback against .99, stable worlds ended with 9.71 regulated and 2.18 constant bodies. Changing worlds ended with 8.04 and 1.25. Both preferential reproduction and differential mortality contributed. In the latter worlds the average frequency of expression at the last occupied tick rose by .174 from births and .168 from deaths. No change came from transmission. That decomposition uses the last occupied population after collapse. The numerical competition score uses the actual final population.

The direct recurrent network performed slightly better on the solitary mixture. Its competitive margin against .99 was similar to the leaky regulator's. Leaky minus direct was +.04 [−.25, +.35] in stable and +.08 [−.42, +.56] in changing worlds. Each faced the same constant separately. A head-to-head contest between those two regulators remains untested here.

## What if everyone uses the same rule?

These populations began entirely regulated or entirely fixed at .99. All rows use the ordinary energy signal, including the cost of reproduction. Counts and births are means per starting world. An extinct population has final size zero.

| Physical world | Retention | Occupied at the end | Living bodies | Births |
|---|---|---:|---:|---:|
| Stable | Fixed | 1,024 / 1,024 | 11.58 | 40.59 |
| Stable | Leaky | 1,024 / 1,024 | 11.90 | 41.32 |
| Changing | Fixed | 913 / 1,024 | 6.46 | 27.68 |
| Changing | Leaky | 1,011 / 1,024 | 9.86 | 39.37 |

In changing worlds the estimated difference in persistence was **9.57 percentage points [7.52, 11.82]**. Regulated populations had 3.39 more bodies [3.19, 3.59] and 11.69 more births [11.43, 11.93] per world. Stable worlds had little room to improve at this population cap.

## Counting energy given to offspring

A second version gave the parent a measurement of its own successful transfer to the newborn. We added it back to the signal used by both private learning and the regulator. The parent still gave up the same actual energy. This programmed correction matters because a single birth is a much larger loss of reserve than most movements.

In changing worlds, correcting that measurement raised pure-population persistence to 964 of 1,024 for fixed retention and 1,018 for the regulator. In mixed worlds it raised the regulated margin against .99 by .88 [.62, 1.18]. The intervention simultaneously changes both learning inputs, so it cannot identify which one explains the benefit.

## Evidence and scope

There were 32,768 simulated population runs across all treatments, allocations and fits. Many of these shared the same initial field, populations and draws. We reduced reciprocal assignments and 128 paired worlds per fit before taking descriptive 95% percentile intervals from 32,768 paired resamples of **eight fit indices**. Each fit had a distinct set of world seeds. The [summary](../results/gate-selection/summary.json) includes every fit and all comparisons.

[Tests](../tests/test_gate_selection.py) verify exact cancellation when both founder labels are inactive, reset at birth, equivalence with the constant learner across births and isolation of the trait's effect at the retention output. The archive checks membership, transmission, extinction times, histories and demographic totals. A population starting half regulated cannot answer whether a single rare carrier could invade.

```bash
python -m unittest tests.test_gate_selection
python -m alife.experiments.gate_selection --device cuda --resume \
  --root results/consolidation/policies
python -m alife.experiments.gate_selection --audit \
  --root results/consolidation/policies --out results/gate-selection
MPLBACKEND=Agg python -m tools.plot_gate_selection
```

The first command after the tests starts new trials in `runs/gate-selection`. The audit reads the released CUDA observations on the CPU. The [training instructions](consolidation.md#reproduce-and-audit) are only needed to refit the regulators.

---

**Related experiment** · [Can selection switch on learning?](brood.md)
