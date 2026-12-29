# Can a population evolve a way of moving through its own births and deaths?

[Artificial Life](../README.md) · [Study 74 in the research log](README.md#74--do-the-families-that-survive-longest-flock-more) · [Glossary of evolution](../GLOSSARY.md#evolution)

> When a whole group shares a brain, every swimmer has the same steering habits. Here each founder starts with its own network and passes a slightly altered copy to its children. We compare descendants with other families that have the same mix of sizes.

**Descendants survived longer and spent less time traveling together than random families of the same sizes.** All seven follow-up populations gave this pair of results. Comparing them only to the original mix of founders would have suggested an increase in flocking.

[Design and calibration](turnover-design.md) · [Births and deaths](../alife/experiments/descent.py) · [Tests on new ground](../alife/experiments/evaluate_descent.py) · [Data](../results/turnover/)

![Populations with different inheritance rules over time. When returned to fresh ground, descendants with mutations show less close travel and longer lives than random families in every hunter block.](../results/turnover/turnover.png)

## Why the comparison matters

In the [earlier group search](pressures.md), one network steered all 14 bodies and whole groups were ranked by survival. Here we started each founder with its own random steering network. Each individual saw its surroundings, fed, spent energy, competed for space and could pay for a child. A newborn inherited steering weights with about one mutation on average. Families could disappear. The experiment assigned no scores and never restored an extinct population.

Now suppose one family comes to dominate a world. Even if its steering network had been drawn at random, the bodies could respond similarly to what they saw. To measure the contribution of the inherited networks we drew **one new network per surviving founder family**, keeping exactly the same number of representatives of each family. We also put back the actual founding weights for those families. Both comparisons tell a different story from simply going back to 14 unrelated founders.

## What persisted

We kept seven hunters for the main estimates, each with 128 worlds, and set aside the hunter used to [choose the metabolic cost](turnover-design.md#calibration-result). Each world started with 14 small bodies and room for 24. Each had 24 optical rays and 24 local samples of the ground. A body could turn, feed and alter the surface. The hunter used a previously trained network. Small bodies could neither see family labels nor learn new weights in a lifetime.

At step 8,192 the condition with mutation had accumulated **421,083 births** across 896 starting worlds. Of 479 occupied worlds, 475 were full and 453 had a single founding family left. The 417 extinctions matter when asking how often this process produces a behavior.

| Birth and contact rules | Worlds occupied | One family left | Mean births per start | Close, aligned neighbor |
|---|---:|---:|---:|---:|
| Inherit with mutation | 479 | 453 | 470.0 | 19.8% |
| Copy exactly | 467 | 437 | 477.8 | 21.7% |
| Draw new weights at birth | 416 | 328 | 441.9 | 12.7% |
| Inherit with mutation, peers hidden | 412 | 392 | 378.1 | 13.6% |
| Inherit with mutation, harmless hunter | 896 | 301 | 272.1 | 27.0% |

The last column counts a nearby, similarly oriented neighbor at a decision. It pools decisions within each hunter block. Short encounters count. We use a separate test for sustained travel as a group. In the last row the hunter can still pursue and make contact. Fewer deaths also leave fewer vacancies for births.

Inheritance with mutation raised the fraction of worlds occupied by 7.0 percentage points compared with redrawing at birth (3.2 to 10.4). Compared with exact copying, the difference was 1.3 points (−1.6 to 4.4). Selection among the starting families had considerable scope even without new mutations.

## A new start with the same number of bodies

For each surviving population we sampled 14 descendants and put their networks in new bodies. Four trials per world shared starting positions, disturbances and fresh ground across comparisons. In one test there was no hunter, mortality or reproduction. We measured the last 96 of 192 steps. Close travel required simultaneous alignment above .90, mean nearest distance below .35 and sustained direction above .80 over 16 steps. In a second test the hunter could kill, bodies could starve and there were no births. Time alive counted each step survived out of 192.

Here are means for the **surviving populations** of the mutation condition. Each hunter has equal weight, with 65, 69, 75, 62, 72, 70 and 66 worlds respectively.

| Steering networks on fresh ground | Close travel | Steps alive | Captured |
|---|---:|---:|---:|
| One of each original founder | 0.00% | 98.84 | 80.5% |
| One random network per surviving family | 10.68% | 103.07 | 77.2% |
| Actual founding network of each surviving family | 8.24% | 111.62 | 70.7% |
| Descendants | 2.96% | 113.51 | 69.1% |
| Same descendants with peer images blocked | 0.00% | 111.39 | 71.5% |

The descendants spent 7.19% of steps close together, compared with 21.17% for random families. They aligned on 28.61% versus 33.15%. Requiring three quarters of the population to be connected by links shorter than .65 reduced joint travel to 1.22% and 5.75%. Average longest runs lasted 2.39 and 8.92 steps. Starvation caused no deaths in these short tests. The survival difference came from capture.

Blocking the descendants' view of their peers removed the remaining group travel and reduced time alive. It also changes other movements. This intervention cannot tell us how much of the survival advantage, if any, came from moving together.

## Include every starting world

The primary comparison gives zero paired change to a world with no descendants. It assigns no artificial lifetime to an extinct body. Relative to random families the change was **−4.13 percentage points of close travel** (−5.90 to −2.69) and **+5.61 steps alive** (4.30 to 6.83). Among occupied worlds alone the changes were −7.72 points (−10.81 to −5.04) and +10.43 steps (8.19 to 12.73).

| Selection history | Travel change vs random families, points | Steps alive vs random families |
|---|---:|---:|
| Mutation | −4.13 | +5.61 |
| Exact copying | −1.55 | +3.33 |
| New draw at birth | −4.48 | −1.41 |
| Peer images hidden | 0.00 | +10.34 |
| Harmless hunter | +5.50 | +0.41 |

These changes include extinctions and use the same viewing conditions on both sides. All fresh survival tests have lethal contact. Descendants from the harmless environment showed more close travel than random families (3.73 to 7.57 points) and a small, uncertain change in survival (−.88 to 1.44 steps). They traveled less together than their own founding networks at matched frequencies (−2.91 points). A change in which families are represented can matter more than changes within families.

In the lethal condition, replacing descendant weights by the actual founding weights of the same families reduced survival by 1.06 steps (.41 to 1.66) and increased close travel by 2.83 points (2.03 to 3.66). With exact copying, descendants and the ancestral replacements had identical measurements in every paired trial. With mutations, members of one family can differ. The random and ancestral controls each use a single network per family. This leaves open whether variation within families disrupts coordination or individual networks themselves have become less likely to form a flock.

In a [follow-up with 453 of these populations](relatives.md), groups of copies traveled together less often than their founder. Mixing relatives reduced travel further. The two changes had opposite effects on survival.

### Every hunter block

| Hunter pairing | Occupied out of 128 | Travel difference, points | Steps alive difference |
|---|---:|---:|---:|
| 175101, calibration | 73 | −4.61 | +5.82 |
| 175102 | 65 | −3.19 | +4.49 |
| 175103 | 69 | −4.70 | +4.61 |
| 175104 | 75 | −2.29 | +6.31 |
| 175105 | 62 | −4.76 | +2.62 |
| 175106 | 72 | −8.80 | +6.18 |
| 175107 | 70 | −3.74 | +6.90 |
| 175108 | 66 | −1.45 | +8.17 |

These are paired changes from random families, with all starts included. The first row uses a new population with the hunter used in calibration. Intervals above describe 32,768 resamples of the other seven whole blocks, seed 183201. Hunters, births and random starts vary together across blocks. Multiple trials of descendants from one world do not give independent evolutionary histories.

The [group search](pressures.md) and this population also differ in metabolic cost (.045 versus .018), density, number of encounters, mutation and time available to adapt. At the earlier cost, all 64 random starting populations in calibration went extinct. The results support a specific conclusion about selection in this habitat. They do not isolate a universal effect of individual competition on flocking.

## Reproduce

The archives include [calibration](../results/turnover/calibration/), [founder weights, endpoint weights and population histories](../results/turnover/descent/) and [fresh trials](../results/turnover/garden/). The CPU audit checks family sizes, energy, stock, deaths, weight bounds, movement and the estimates. Resource balances include the actual representable stock added to a cell. Near capacity, very small increases can round to zero in a 32-bit field. The audit also checks the difference from the nominal refill against a rounding bound.

```bash
python -m alife.experiments.turnover --out results/turnover/calibration --audit
python -m alife.experiments.descent --out results/turnover/descent --audit
python -m alife.experiments.evaluate_descent --root results/turnover/descent --out results/turnover/garden --audit
python -m tools.plot_turnover
python -m unittest tests.test_turnover tests.test_descent tests.test_evaluate_descent
```

For fresh runs use the same three experiment modules in order with `--device cuda` and default output directories. For replay keep the paths above and replace `--audit` with `--device cuda --reproduce`. Add `--capture 16` to the first two commands to use the original graph execution. The archived runs used PyTorch 2.7.1 with CUDA 12.6. Small numerical differences can propagate through reproduction.

---

**Related experiment** · [Is it easier to travel with copies of yourself than with relatives?](relatives.md)
