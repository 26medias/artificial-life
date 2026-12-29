# Learning changed which bodies left more descendants

[Artificial Life](../README.md) · [Study 32 in the research log](README.md#32--can-a-useful-trait-leave-the-whole-population-worse-off) · [Glossary of evolution](../GLOSSARY.md#evolution)

> A newborn here may inherit a pump that lets it exchange energy at a touch. Owning it has a price. We can compare which families spread inside a population with how well the whole population fares.

Giving an organism a pump allows it to withdraw or offer energy in contact. The pump can also waste energy on a miss. When activation was cheap and carriers could learn when to use it, they spread in a mixed population. When they issued pump commands at random, they lost ground at **every tested price**. Populations in which all bodies had pumps ended smaller than populations in which nobody did.

[Study design and prior pilot](pump-access-design.md) · [Implementation](../alife/experiments/pump_access.py) · [13,312 population runs](../results/pump-access/) · [Paired estimates](../results/pump-access/summary.json)

![The competitive advantage of pump access changes sign with operating expense. The same comparison with random pump commands stays negative.](../results/pump-access/cost.png)

## What was inherited?

A single binary trait enabled a body's transfer organ. Neither the local sensory array nor appearance depended on that trait. Bodies without a pump could still be charged by someone else's withdrawal or receive an offer. Their own pump commands were ineffective and free. Every active pump paid the price of each nonzero command, even when it missed. No body paid a separate charge for carrying the organ.

Eight bodies competed for replenishing stock. Every organism learned movement and pump preferences from its own change in reserve using the [two-action private learner](exchange.md). The control removed only the pump action features for all individuals. This made those choices uniform throughout life and also removed the pump weights' contribution to the bound on total actor size. Movement still learned.

Each newborn received 1.8 units of energy from its parent and the same pump trait. There was no mutation. A new motor policy, value estimate and traces started at zero. A body died when it ran out of energy or reached its sampled age limit, between 384 and 640 ticks. No parent could pass on a practiced action. The parental charge for reproduction entered its next update as part of its change in reserve.

## Four carriers among eight founders

The score is the final number with pumps minus the number without. Zero includes extinction of the whole population. We reversed the placement of the two traits and averaged the two results for each world. Each row has 256 paired starting worlds. The run lasts 2,048 decisions.

| Maintenance | Pump price | Learns both actions | Learns movement only |
|---|---:|---:|---:|
| .013 | .002 | +2.45 [2.12, 2.77] | −3.95 |
| .013 | .004 | +.51 [.17, .84] | −5.24 |
| .013 | .006 | −1.73 [−2.04, −1.42] | −6.47 |
| .016 | .002 | +1.23 [.98, 1.49] | −3.24 |
| .016 | .004 | −.35 [−.61, −.09] | −4.32 |
| .016 | .006 | −1.75 [−2.01, −1.49] | −4.91 |

At maintenance .013 and the lowest price, the average final population contained 4.20 carriers and 1.75 noncarriers. At the highest price it contained 2.12 and 3.85. The paired difference in margins between those prices was +4.18 bodies [3.73, 4.63]. At the low price, enabling pump learning improved the competitive margin by 6.40 [5.97, 6.82].

At the lower price, births accounted for +.089 and deaths for +.143 of the mean change in carrier frequency. At the higher price those changes were −.060 and −.041. The frequency decomposition stops at the last occupied cohort for extinct worlds. The competition score always uses the actual final counts. The transmission term was zero.

## The cost to a population

We also ran each setting with everyone equipped and with nobody equipped. Columns give the number of occupied worlds out of 256, and mean final size including extinct worlds. The same matched population without pumps serves as the control across prices, since no body in it incurs the pump expense.

| Maintenance | Pump price | Occupied with / without | Mean size with / without |
|---|---:|---:|---:|
| .013 | .002 | 247 / 254 | 5.73 / 7.17 |
| .013 | .004 | 238 / 254 | 4.82 / 7.17 |
| .013 | .006 | 236 / 254 | 4.16 / 7.17 |
| .016 | .002 | 206 / 236 | 3.05 / 5.31 |
| .016 | .004 | 173 / 236 | 2.25 / 5.31 |
| .016 | .006 | 166 / 236 | 1.92 / 5.31 |

At the primary high price and maintenance .013, removing all pumps increased persistence by 7.03 percentage points [3.91, 10.16]. At the lowest price carriers could outcompete others while pure populations of carriers averaged 1.44 fewer living bodies [1.22, 1.66]. This consequence involves a designed transfer loss, operating cost, movement and competition for food. The measurements describe this economy.

## One rare founder

One carrier can fail to leave a lineage even under conditions favorable to carriers overall. At the cheaper maintenance cost, we compared one carrier among seven noncarriers with one noncarrier among seven carriers. The two rare founders began in the same position with different competitors. Every original founder had aged out by the final count.

| Price | Worlds retaining rare carrier descendants | Mean number | Worlds retaining rare noncarrier descendants | Mean number |
|---|---:|---:|---:|---:|
| .002 | 124 / 256 | 1.73 | 43 / 256 | .32 |
| .004 | 103 / 256 | .99 | 64 / 256 | .69 |
| .006 | 80 / 256 | .71 | 81 / 256 | 1.07 |

At the low price only 13 of the 256 worlds ended populated exclusively by descendants of that original carrier. Retaining some descendants and displacing every alternative are different outcomes. These probabilities cover the tested horizon only.

## Why might an expensive pump do badly?

At maintenance .013 and price .006, in the first 128 decisions of life, pump carriers averaged a net loss of .00069 per step while noncarriers gained .00159. At age 256 and above, carriers gained .00658 and noncarriers .00626. Carriers' offers fell from 18.5% to 6.4% of their commands across those age groups. An adult advantage can coexist with a disadvantage over the life cycle.

These are pooled rates per living decision in mixed worlds, before reproductive transfers, storage overflow and age removal. They cover different sets of survivors. This comparison cannot identify the causal contribution of juvenile learning, survival bias or age-specific opportunities.

## Reproduce and audit

```bash
python -m unittest tests.test_pump_access
python -m alife.experiments.pump_access --device cuda --resume
python -m alife.experiments.pump_access --out results/pump-access --audit
MPLBACKEND=Agg python -m tools.plot_pump_access
```

The archive contains 52 conditions with 256 worlds apiece, including reciprocal assignments and four runs with all transfer organs silenced. The silent margins canceled exactly. The [audit](../alife/experiments/pump_access.py) checks cohort history, extinction, births and deaths by trait, transfer and cost totals, all six age and trait groups and the reported effects. Brackets show descriptive 95% percentile intervals from 32,768 paired resamples of the 256 independent starting world sets. A separate exploratory pilot informed the design.

---

**Related experiment** · [Can individuals learn when to take energy from one another?](exchange.md)
