# Why did the ability to link sight and smell cost a lineage time alive?

[Artificial Life](../README.md) · [Study 63 in the research log](README.md#63--does-learning-to-connect-sight-and-smell-help-a-family-survive) · [Glossary of evolution](../GLOSSARY.md#evolution)

> Imagine learning to recognize a meal by smell during the day and relying on that skill at night. In a crowd, a mix of different odors can be misleading. Families with and without this ability compete over several days.

**Removing the price of movement at night brought the learners close to an even share.** Their share of time lived rose from 46.66% to 50.58%, a gain of 3.92 percentage points (95% interval +3.28 to +4.59). All seven follow-up motors improved. With free movement the interval for the share itself includes 50%. These observations support a cost to acting on the association. They leave open whether that association would give a consistent advantage at zero price.

[Original observation](daylight.md) · [Follow-up design](night-cost-design.md) · [Measurements](../results/night-cost/summary.json) · [Simulation](../alife/experiments/night_cost.py) · [Motor intervention](../alife/analysis/commands.py)

![Seven paired increases in time lived after the price change, followed by the census trajectories and separate tests of activity and direction](../results/night-cost/night-cost.png)

## Change the price for everyone

Each world started with four founders of each type. All could remember contacts by sight and by smell. The first type could also learn 54 connections between the two senses from simultaneous scenes. The second type kept these connections at zero. All motor weights came from earlier [training by sight](nocturnal.md). Each newborn inherited a type and began with empty memory, fresh chemical wiring and no learned connections. Each type could gain or lose ground through births and deaths. There was no mutation.

In 48 ticks of light and 48 of darkness, an active step normally costs .016 units of energy on top of the basal expenditure. In the price intervention we waived that cost for both types in darkness, keeping everything else about moving the same. Bodies received no direct signal of the price. We ran eight complete cycles, with new worlds compared to the original experiment.

| Price at night | First dusk | One night | Two nights | Four nights | Eight nights | Final 95% interval |
|---|---:|---:|---:|---:|---:|---:|
| .016 | 50.00% | 49.94% | 48.89% | 47.73% | 46.66% | 45.92–47.32% |
| Zero | 50.00% | 50.13% | 50.19% | 50.22% | 50.58% | 49.85–51.42% |

For each world the primary measure divides the difference in accumulated time lived by the total. The normalized advantage rose from −.06679 to +.01154, a change of **+.07833** (+.06551 to +.09184). The share is half of one plus the normalized advantage. This includes every population, even if both types went extinct.

The learners made about 170 extra movements for every 1,000 decisions at night under **both** prices. Under the ordinary price those additional movements cost 2.74 units (2.54 to 3.01). There was little additional intake to cover them.

| Night events per 1,000 living decisions | Learners | Other residents | Difference and 95% interval |
|---|---:|---:|---:|
| Usual cost, moves | 452.87 | 281.59 | +171.28 [+159.04, +187.95] |
| Usual cost, gains | 18.57 | 18.69 | −.12 [−.70, +.49] |
| Usual cost, harm | 17.90 | 18.37 | −.48 [−.82, −.16] |
| Free, moves | 454.54 | 285.14 | +169.40 [+161.28, +180.95] |
| Free, gains | 17.77 | 18.29 | −.52 [−.83, −.09] |
| Free, harm | 17.27 | 18.12 | −.86 [−1.14, −.55] |

Harm affects a separate health reserve. The price change can alter which residents live, which surfaces are available and how much competition each body encounters. Extinction of both types fell from 23.27% of worlds at the usual price to 8.59% with free movement at night. For learners, births rose from 7.66 to 11.07 per world. The other type's births rose from 9.08 to 10.51. Both lineages benefited in absolute time lived. The experiment measures the response of the whole population to a price change.

## Which part of movement mattered?

A motor distribution over rest and eight steps can be separated into a probability of moving and a distribution of directions conditional on moving. For each body we ran two private copies of its motor on the **same actual life**. Only one copy could learn the link. We combined their proposals, then drew one command. The second lineage always took both parts from the unlinked copy. The table changes which parts the first lineage took from the learning copy, with the usual cost for both lineages.

| Part influenced by the link | Share at tick 768 | Difference from using both | Extra moves at night¹ | Extra gains¹ | Extra harm¹ |
|---|---:|---:|---:|---:|---:|
| Both | 46.66% [45.92, 47.32] | — | +171.28 | −.12 | −.48 |
| Activity only | 48.20% [47.58, 48.79] | +1.54 pp [+.63, +2.31] | +169.22 | +.71 | +.73 |
| Direction only | 49.52% [49.10, 49.90] | +2.86 pp [+2.23, +3.58] | +3.66 | −.03 | +.10 |

¹ Difference between the lineages per 1,000 living decisions at night. Rates are computed within assignment and motor before averaging. Intervals in the first two numeric columns use the starting motor as the unit.

Activity alone reproduced much of the additional expenditure. It also produced more gains **and** more harm. Direction alone left a small disadvantage. The crossed distributions are artificial controls. An early change in direction can change the next choice of whether to move, and vice versa. The two effects need not sum to the full result. The [next test](arbitration-design.md) asks whether experience can train a body to regulate how strongly the acquired map influences action.

## Every starting motor

Entries are the percent of time lived by the first lineage. The first row was used for development. Each treatment used 128 worlds per motor and a repeat with the assignment of types to founders exchanged. All first-day counts matched across treatments up to that exchange. Intervals use 32,768 paired resamples of the other seven motors. They are descriptive and pointwise.

| Motor | Both, usual | Both, free | Activity, usual | Direction, usual |
|---|---:|---:|---:|---:|
| 167011 | 45.43 | 49.71 | 48.14 | 50.36 |
| 167017 | 46.77 | 49.72 | 48.54 | 49.96 |
| 167029 | 47.77 | 52.57 | 47.07 | 50.35 |
| 167037 | 44.74 | 50.14 | 47.52 | 49.43 |
| 167049 | 46.56 | 50.33 | 47.25 | 49.31 |
| 167061 | 46.33 | 50.40 | 48.85 | 49.47 |
| 167071 | 47.92 | 51.65 | 49.22 | 49.65 |
| 167079 | 46.54 | 49.24 | 48.95 | 48.45 |

## Reproduce

With the [framework installed](../README.md#reproduce), verify the motor controls and recompute all estimates from the saved counts on CPU. The audit also checks the population accounting, energy, movement and first-day matches. The largest absolute energy discrepancy was below .000004.

```bash
python -m unittest tests.test_night_cost
python -m alife.experiments.night_cost --out results/night-cost --audit
python -m pip install -r requirements-figures.txt
python -m tools.plot_night_cost
```

All 64 competition batches reproduced exactly on the same GPU using PyTorch 2.7.1 on CUDA. To generate a fresh archive and replay it on the same backend, run the following commands. CPU runs draw different worlds.

```bash
python -m alife.experiments.night_cost --device cuda
python -m alife.experiments.night_cost --device cuda --reproduce
python -m tools.plot_night_cost --root runs/night-cost
```

---

**Related experiment** · [Can an animal learn when to trust its nose?](arbitration.md)
