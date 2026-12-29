# Selection favored different rates of forgetting

[Artificial Life](../README.md) · [Study 27 in the research log](README.md#27--can-animals-inherit-how-quickly-they-forget) · [Glossary of evolution](../GLOSSARY.md#evolution)

> Parents here pass on how fast changes in their movement habits fade. Their children start without those habits. We can raise families in worlds with reliable or unreliable controls and then put them on the same ground.

[Design](learning-ecology-design.md) · [Selection records](../results/learning-ecology/selection/) · [Competition and estimates](../results/learning-ecology/competition/) · [Population recorder](../alife/analysis/cohorts.py)

Every body in this study has to [learn how to move](motor-learning.md). A newborn inherits how fast its weights fade. It gets none of the movements its parent learned. **Stable populations evolved to keep more of each update. Their descendants still outnumbered the other lineage when both were tested with changing motors.** The environment changed the size of that advantage.

![Mean inherited retention, fraction of populations still occupied and the results of competing lineages in two habitats](../results/learning-ecology/selection.png)

## What could evolve?

Twelve founders share a renewing landscape. Their movements deplete it. Individuals with enough energy can reproduce into a vacant slot and pay the entire starting reserve of their offspring. The [mechanics](../alife/experiments/learning_ecology.py) set the lifespan, metabolic costs, development and learning rule. Each body draws a private motor angle at birth. An accident turns the motor around after movement, without warning. Individuals know neither the mounting nor the risk.

The inherited retention factor multiplies both a private actor and a private critic before the next update. A second inherited number has no effect. Initially each has a mean of .99000 in every world. Both mutate at birth. All other behavioral parameters remain fixed. In separate silent populations, the first gene also has no effect and everyone uses .99. The simulation supplies no fitness score. The actual outcomes of births and deaths determine the next population.

An early pilot gave all founders exactly the same lifespan and filled every slot at the start. With no vacancies before the age limit, otherwise well-fed populations died together. Independent age limits from 288 through 480 ticks allowed overlapping generations. The [design](learning-ecology-design.md) describes pilots, excluded seeds and the subsequent comparisons.

## What changed over 4,608 ticks?

Each row represents 256 worlds at a basal cost of .020. A world is occupied if at least one body is still alive. Retention and marker are means over worlds using each world's last occupied cohort. The last column includes only worlds occupied at the end. Persistence and births include all worlds.

| Risk per tick | Occupied | Mean final size | Mean births | Retention | Marker | Retention if occupied |
|---|---:|---:|---:|---:|---:|---:|
| Zero | 256 | 11.88 | 136.43 | .99694 | .99001 | .99694 |
| 1/256 | 243 | 10.05 | 126.27 | .99392 | .99027 | .99418 |
| 1/128 | 182 | 5.87 | 85.06 | .99185 | .98959 | .99257 |
| 1/64 | 51 | .99 | 30.45 | .99077 | .98933 | .99137 |

The primary difference, 1/128 minus zero risk, was **−.00509** with a descriptive 95% interval from −.00584 to −.00436. Both groups retained more than their founders. For scale, with no further learning a weight multiplied by .99694 would halve in about 226 updates. At .99185 it would halve in about 85. Those numbers illustrate the mean rates. A real weight also changes with each learning signal.

The linked marker contrast was −.00042 [−.00133, +.00050]. When expression was disabled, the retention contrast fell to −.00027 [−.00110, +.00055]. Subtracting that silent contrast gave −.00482 [−.00588, −.00376]. Drift and hitchhiking can move either number, but these controls support an effect of expressing the retention gene.

In stable worlds, births contributed +.00459 to the shift in retention, deaths +.00326 and transmission −.00090. Under 1/128 risk these contributions were +.00236, −.00023 and −.00028. The [accounting](../alife/analysis/demography.py) compares successful parents and deaths with the previous population mean and sums newborn deviations from their actual parents. It stops before extinction, where a living mean would be undefined. These terms describe who contributed to the changes. They do not assign independent causes to events in a shared environment.

At basal cost .025 only 22 of 256 changing populations persisted, versus all 256 stable ones. The last occupied contrast stayed negative at −.00595. The few changing survivors had mean retention .99450 compared with .99216 across the last cohorts of all changing populations. Restricting the comparison to survivors would change the question.

## Do descendants do best at home?

Sample six genomes from each matched pair of stable and 1/128 sources. Give all twelve new bodies independently mounted motors, empty memories and the same starting reserve. Compete in new worlds without mutation. Exchange which six starting positions receive each origin and average both assignments. Count living descendants of each origin after 1,536 ticks. A world with no survivors contributes zero.

| Test risk | Changing minus stable descendants per 12 slots | 95% interval | Both sources persisted, 182 pairs |
|---|---:|---:|---:|
| Zero | −3.72 | [−4.42, −3.02] | −3.01 |
| 1/128 | −1.05 | [−1.57, −.53] | −.69 |
| Change in advantage | +2.67 | [+1.91, +3.43] | +2.32 |

The planned score divides these differences by twelve. Its interaction was **+.223** [.159, .286]. When only pairs with both sources still alive were included, it was +.193 [.114, .272]. With both lineages forced to use .99, reciprocal assignment canceled the origin difference exactly in every world. All intervals resample 256 matched source indices, or 182 in the conditional comparison, 32,768 times. The different tests, siblings and starting assignments within each index stay together.

Changing the test environment reduced the stable lineage's advantage. It did **not** reverse it. Survival under frequent changes can favor faster forgetting relative to a stable habitat without producing a population that wins in its own habitat. These results concern a single starting frequency and a finite horizon. They do not establish whether a rare variant can invade.

## An issue with learning from bodily energy

Producing an offspring removes 1.65 units of energy from a parent. To the learning rule, this looks like a loss of 33 learning units after a movement. In a diagnostic condition an internal receptor reported the amount allocated to a newborn. Parents could discount that amount in their update. They still paid every unit.

At 1/128 risk, this raised persistence from 182 to **216 of 256** worlds, a difference of 13.3 percentage points [7.8, 18.8]. Mean births rose from 85.06 to 108.72 and final size from 5.87 to 8.28. At zero risk all populations persisted under both rules and mean births differed by .02 [−.32, +.37]. The retention difference across hazards persisted at −.00416. This treatment changes both the bodily reading and how it enters the update. It supplies an explicit correction. Whether neural regulation can learn a useful distinction from experience remains open.

## Reproduce

Use the [project environment](../README.md#reproduce). The selection and competition runs used CUDA. Different devices can change stochastic trajectories. The last command checks the stored histories, founder draws, descendant genotypes, attribution sums, silent comparisons and summary on CPU.

```bash
python -m alife.experiments.learning_ecology --device cuda --resume
python -m alife.experiments.evaluate_learning_ecology --device cuda --resume
python -m tools.plot_learning_ecology
python -m alife.experiments.evaluate_learning_ecology --audit \
  --root results/learning-ecology/selection --out results/learning-ecology/competition
```

The plotting command reads the published archive by default. The [tests](../tests/test_learning_ecology.py) cover payment on successful births, independent private state, altered actuators, extinction, corrupted accounts and reversal of origin tags.

---

**Related experiment** · [Would the ability to adjust forgetting spread?](gate-selection.md)
