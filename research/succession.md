# Can a successful group leave a lasting population?

[Artificial Life](../README.md) · [Study 44 in the research log](README.md#44--can-two-kinds-of-grazer-live-together) · [Glossary of evolution](../GLOSSARY.md#evolution)

> A grazer can open the ground for others, then leave the spot depleted. Its children will have to make a living on the same ground. We follow families with different senses through repeated births and deaths.

**Starting with two controller types added 135 occupied ticks** compared with the average of the two single-type starts. Coexistence was brief. By tick 2,304 only 146 of 896 mixed worlds still had any bodies. In 140 of those worlds every survivor descended from a founder with vision. In six, all descended from a founder with ground sensing alone.

[Inspect a mixed population](https://26medias.github.io/artificial-life/inspect.html?record=succession-mixed.json) · [Design and pilot](succession-design.md) · [Census histories](../results/succession/) · [Fitted controllers](../results/grazing/policies/)

![Population sizes at five checkpoints, duration by training pair and composition of mixed worlds](../results/succession/succession.png)

## Who inherited what?

Fourteen founders moved through a covered surface. Pressure opened material to consumption. Repeated use depleted the accessible stock. A body that reached sufficient reserves could pay for an offspring. A body without energy died. Even well-fed bodies died between ages 480 and 960. The 24 available places could be reused. Populations received no immigrants.

In each pair, one network had been selected for survival with vision and two ground readings. The other had been selected with ground readings alone. The [earlier searches](grazing-design.md) used short encounters with no births. Here a successful parent passed its network, sensor complement and family marker intact to its newborn. There was no mutation or private learning. The environment determined which of these existing types left descendants. Controllers had no access to tags, family identity or the population census.

Start with 14 of either type or seven of each. Repeat each composition under two physical rules. When reserves would overflow, a body either removes the whole offered share and discards the surplus, or leaves that surplus in place. No controller gets a choice about consumption. The latter intervention tests a change to the physical environment. Inferring deliberate restraint from this comparison would be a mistake.

## More occupied ticks, nearly the same chance of reaching the end

For each of seven previously unexamined pairs we started 128 new matched worlds per condition. The first controller pair had informed the design and is reported separately. Duration counts post-step ticks with at least one body alive. Survivors at the time limit contribute 2,304 ticks, so duration is a restricted measure.

| Start | Ordinary duration | Occupied at end | Leave surplus duration | Occupied at end |
|---|---:|---:|---:|---:|
| Vision and ground | 1,285.5 | 144 / 896 | 1,307.5 | 159 / 896 |
| Ground only | 1,164.6 | 14 / 896 | 1,165.3 | 14 / 896 |
| Seven of each | 1,360.5 | 146 / 896 | 1,389.8 | 172 / 896 |

The planned comparison under ordinary intake was mixed duration minus the mean of the two single-type durations. It gave **+135.5 ticks** with a descriptive 95% interval of [+42.1, +237.4]. Six of seven pairs favored the mixture. The mixture also lasted 75.0 ticks longer on average than a population with vision throughout. At the final census only two additional mixed worlds remained occupied relative to that population. An early advantage can matter even when a late census barely changes.

The other planned comparison left surplus in place. Averaging over the three compositions gave **+17.3 ticks** [−5.2, +39.4]. The interval includes both a slight decrease and a modest gain. Within the mixed condition alone the difference was +29.3 [+8.8, +49.9]. The two rules can change later access, movement and competition. They do not isolate a social behavior.

## The transition through the first generation

Each count below is the number of mixed worlds under the ordinary rule. A family counts if the founder or a descendant is still alive. By tick 1,536 every founder has reached its age limit or died earlier.

| Tick | Both types | Vision families only | Ground families only | Empty | Mean bodies |
|---:|---:|---:|---:|---:|---:|
| 192 | 896 | 0 | 0 | 0 | 21.49 |
| 384 | 896 | 0 | 0 | 0 | 23.95 |
| 768 | 436 | 442 | 8 | 10 | 10.35 |
| 1,536 | 1 | 193 | 18 | 684 | 2.90 |
| 2,304 | 0 | 140 | 6 | 750 | 1.68 |

The mixed populations averaged 26.47 successful births. Founders with vision and their descendants accounted for 22.80 of those births on average. Only 269 of the original 12,544 mixed founder families remained across all worlds at the end. In the single-type controls we split the founders into two neutral tags. Both tags remained in 63 of the 144 surviving worlds with vision and two of the 14 surviving worlds without it. This is evidence of a difference between actual controller types and arbitrary family labels.

Leaving surplus on the ground preserved both types in just one of the 896 mixed worlds. Another 163 had only sighted descendants and eight had only descendants with ground sensing alone.

The results are consistent with several mechanisms. A mixture can alter depletion early, or allow the type that fits each world to take over. Two types can also compete asymmetrically for vacancies. The experiment changes the network along with its sensory access. It cannot isolate the value of an eye, establish cooperation, or say whether a population could persist indefinitely.

## Each training pair

The first three numbers are mean durations with ordinary intake. The mixture contrast compares column four with the mean of the two preceding columns. The last column averages the effect of leaving surplus in place across the three starts.

| Fit | Both senses | Ground only | Mixed | Mixture contrast | Surplus effect |
|---|---:|---:|---:|---:|---:|
| 149021, pilot pair | 1,319.3 | 1,025.2 | 1,156.0 | −16.2 | +16.4 |
| 149033 | 1,079.4 | 962.3 | 1,227.0 | +206.2 | +20.4 |
| 149047 | 1,233.1 | 1,296.4 | 1,244.6 | −20.2 | +12.2 |
| 149057 | 1,112.7 | 1,138.0 | 1,138.3 | +12.9 | −37.4 |
| 149069 | 1,520.8 | 1,021.5 | 1,650.4 | +379.3 | +13.1 |
| 149083 | 1,307.5 | 1,159.2 | 1,459.0 | +225.7 | +13.6 |
| 149101 | 1,439.1 | 1,289.3 | 1,476.4 | +112.2 | +69.4 |
| 149113 | 1,305.9 | 1,285.2 | 1,327.8 | +32.2 | +30.2 |

Even in fresh worlds the pilot pair went in the opposite direction to the main estimate. Eight of its 128 mixed populations reached the end, all with only sighted descendants. The intervals use 32,768 paired bootstrap draws over the other seven controller pairs, seed 151073. Each pair used its own set of worlds. Measurements within a pair are repeated trials. The small number of pairs, short training horizon and bounded follow-up limit generalization.

## Reproduce

With the [project environment](../README.md#reproduce) and the supplied policies, verify the histories and regenerate the figure on CPU.

```bash
python -m alife.experiments.grazing --out results/grazing/policies --regimes survival ground --audit
python -m alife.experiments.succession --root results/grazing/policies --out results/succession --audit
python -m tools.plot_succession
python -m unittest tests.test_succession
```

The audit checks policy and experiment settings, initial endowments, census continuity by tag, extinctions, family counts, age deaths, capacity, energy budgets and stock conservation. It recomputes all summary statistics from stored measurements. To repeat all trajectories in a fresh directory run

```bash
python -m alife.experiments.succession --root results/grazing/policies --out runs/succession --device cuda
python -m tools.plot_succession --root runs/succession
```

Use `--device cpu` for a CPU run. The [experiment](../alife/experiments/succession.py) uses the existing runtime for births, deaths and slot allocation. The [test suite](../tests/test_succession.py) checks inheritance, exact birth costs, loss of optical input and overflow settlement. The replay follows an illustrative world. All statistics include extinctions.

---

**Related experiment** · [Do the families that survive longest flock more?](turnover.md)
