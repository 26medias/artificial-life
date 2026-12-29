# Can the capacity to learn arise in a reproducing population?

[Artificial Life](../README.md) · [Study 84 in the research log](README.md#84--can-selection-switch-on-learning) · [Glossary of evolution](../GLOSSARY.md#evolution)

> The founders can remember their meals. A second ability, changing how often they repeat a movement, starts switched off. Children inherit a number that can turn up that kind of learning. We watch what happens through actual births and deaths.

**A signed learning rate evolved from zero.** On stationary ground the rate rose in all 12 follow-up comparisons with a gene that could mutate but had no effect. After 2,048 decisions, 69.8% of populations with the gene expressed still had living members, compared with 55.7% when it was silent. For moving bodies the rate also tended to rise, but fewer populations persisted.

[Protocol and calibration](brood-design.md) · [Habitat](../alife/habitats/brood.py) · [Experiment](../alife/experiments/plasticity.py) · [Demographic accounting](../alife/analysis/demography.py) · [Data](../results/brood/populations/summary.json)

![In anchored populations a learning coefficient rose across six censuses while a neutral marker and silent control stayed near zero. Population persistence differed across movement and supply conditions.](../results/brood/brood.png)

## Where the learning came from

We supplied a [trained controller](hunger.md), private sensory associations and a [rule for adjusting motor preferences](motor-history.md). One inherited number multiplies the private update. Positive values favor choices followed by a better than expected change in energy plus integrity. Negative values reverse that signal. A second number serves as a neutral marker. Both start at zero in all twelve founders. Both mutate at each birth. The child inherits neither memories nor learned preferences.

Every world starts with 24 slots on an eight-unit periodic square. The body senses spectra at its four tips and measures both reserves. At age twelve or older a survivor with at least ten units in **each** store can request a birth. The parent pays five from each store only if the child gets a slot. Newborns start nearby, compete for the same food and start acting one decision later. Bodies die on reserve depletion or at a lifespan limit between 96 and 192.

The first environment failed a [calibration test](brood-design.md#the-first-habitat-failed-this-test). Replacing 25% of missing stock per step left only 12 of 64 stationary populations occupied at decision 512 under the strictest birth threshold. At 30%, 51 remained. We used 30% for the main comparison and retained 25% as a scarce environment. The calibration used no mutations.

## Follow a gene through births and deaths

We kept the mean coefficient of the last living population in every world, including those that went extinct. The active mean rose from .008 at decision 64 to .142 at 256, .451 at 1,024 and .618 at 2,048. The silent mean ended at −.047. The paired difference was **+.665** (95% interval .614 to .717). In the four earlier development pairs the differences were .452, .462, .622 and .612.

For each decision with living successors, count the deviations of successful parents from the old mean, subtract the deviations of bodies that died and add the changes at transmission. Divide each contribution by the new population size and sum over time. This recovers the change from the common start at zero.

| Inherited learning coefficient | Births | Deaths | Transmission | Last living mean |
|---|---:|---:|---:|---:|
| Expressed | +.459 | +.251 | −.093 | +.618 |
| Silent | −.003 | −.025 | −.019 | −.047 |

Positive contributions from deaths mean that individuals with lower coefficients tended to disappear. Mutation and clipping partly offset the shift. The difference in the neutral marker was +.005 (−.052 to .060). Counting extinct worlds as zero at the endpoint still gave a learning coefficient difference of +.613 (.566 to .660).

The expressed rate averaged .849 in populations still occupied at the end and .090 at the last census before extinction in the others. These groups formed during the experiment. Conditioning on persistence alone would overstate the average shift.

## Does a rising rate help the whole population?

Each pair of numbers gives the expressed and silent populations in that order. Births are per starting world, including zeros. The coefficient column gives expressed minus silent. All use the immediate controller.

| Setting | Last mean difference | Births | Occupied at end |
|---|---:|---:|---:|
| Anchored, 30% | +.665 | 583.5 / 384.5 | 69.8% / 55.7% |
| Moving, 30% | +.102 | 679.6 / 691.8 | 75.9% / 79.4% |
| Food moves, 30% | +.732 | 1,319.7 / 1,175.7 | 100% / 100% |
| Anchored, 25% | +.238 | 132.4 / 59.2 | 21.4% / 6.9% |

For moving bodies the coefficient difference was positive in 11 of 12 pairs (.059 to .145), yet the occupied fraction fell by 3.5 percentage points (−5.5 to −1.7). A trait can spread among competing individuals even when fewer populations last. With the alternative latent regulator the corresponding coefficient differences in table order were +.521, +.208, +.574 and +.118.

In the main setting, each starting world with the gene expressed averaged 19,567 individual decisions and 586 deaths. About 446 deaths were from energy depletion, 74 from injury and 65 from aging. Silent worlds averaged 15,028 decisions and 390 deaths. More births and more time occupied change the number of opportunities for death. These counts cannot determine how the same newborn would fare alone. We test that [separately](offspring.md).

## What a parent learns after paying

Private motor weights had changed on 80.7% of live decisions in the main expressed setting, versus zero with the gene silent. Every decision immediately following a successful birth gave a change below the parent's running baseline. In an observer calculation, adding the ten exported units back for just this update reduced that fraction to 4.76%.

Across those opportunities, charging the parent raised the chance of repeating its last command by 4.01 percentage points on average compared with the adjusted update. A negative change can discourage a recent switch. Mean total variation between the two action distributions was .111. We never executed the alternative choice here. The [individual parent experiment](fecundity.md) follows its consequences.

During development, the observer initially mixed raw and fractional units for this comparison. We corrected it and regenerated the 17 affected files. Only the adjusted negative counts, repeat probabilities and distribution distances changed. All population histories and endpoint traits agreed exactly.

## Reproduce

Each fitted pair supplied 64 matched starting worlds in each of 16 conditions. We used the original [eight pairs](../results/hunger/policies/) and [eight new pairs](../results/brood/policies/). All estimates weight each of the twelve follow-up pairs equally. The pointwise intervals resample whole pairs 32,768 times. The intervention changes how a designed learning rule contributes to behavior. The result leaves open how a learning rule itself could originate.

```bash
python -m alife.experiments.brood --out results/brood/calibration --audit
python -m alife.experiments.provision --out results/brood/provision --audit
python -m alife.experiments.hunger --out results/brood/policies --modes immediate latent --seeds {187109..187116} --audit
python -m alife.experiments.plasticity --out results/brood/populations --audit
python -m tools.plot_brood
```

Use Bash for the seed range. To regenerate the CPU populations, replace `--audit` with `--reproduce` in the population command. To repeat training, make that substitution in the training command and add `--device cuda --graph`. The population audit verifies physical and demographic balances, final inherited samples, the decomposition for each trait and the reported contrasts.

---

**Related experiment** · [Do offspring live longer with an inherited tendency to learn?](offspring.md)
