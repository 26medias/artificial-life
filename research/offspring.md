# Does an inherited tendency to learn help a newborn on fresh ground?

[Artificial Life](../README.md) · [Study 85 in the research log](README.md#85--do-offspring-live-longer-with-an-inherited-tendency-to-learn) · [Glossary of evolution](../GLOSSARY.md#evolution)

> A family can prosper in a crowd without its children doing especially well alone. Here we take the tendency to learn from movement that descendants inherited, give it to solitary newborns and compare each with a copy that cannot use it.

**In the main test it shortened life.** Individuals with the inherited rate survived 83.44 of 192 decisions. Setting the rate to zero in the same individuals increased that to 90.33. The inherited rate still worked far better than reversing its sign or substituting a neutral gene from the same body.

[Design](offspring-design.md) · [Source populations](brood.md) · [Experiment](../alife/experiments/offspring.py) · [All comparisons](../results/offspring/gardens/summary.json) · [CPU check](../results/offspring/cpu/reference.json)

![Mean lifetimes with five rates, the effect of inherited learning in six environments and the agreement between two separate sets of test lives.](../results/offspring/offspring.png)

## Give one newborn five different lives

The source populations competed, reproduced and aged. Now take every living donor after 2,048 decisions on anchored ground with 30% replenishment. Give its inherited numbers to a solitary body with fresh reserves, no offspring and empty memories. Use the same trained controller. Match starting conditions, materials, disturbances and sampling draws when changing the learning rate. The first two choices must agree before a learned change can affect a command.

In the reference comparison we started from 704 worlds across eleven follow-up fits of the immediate controller. **495** still had descendants. They contributed **6,918** inherited samples with the gene expressed in their source populations. Every row below tests those same samples. Time counts decisions survived. Food and injury are cumulative per starting body.

| Rate at birth | Time | Alive at 48 | Alive at 192 | Food | Damage | Starved |
|---|---:|---:|---:|---:|---:|---:|
| Zero, the founding value | 90.33 | 47.2% | 38.9% | 201.81 | 33.63 | 29.7% |
| Inherited | 83.44 | 45.0% | 32.8% | 203.47 | 31.30 | 32.9% |
| One, the original private learner | 81.80 | 44.3% | 31.5% | 201.48 | 30.11 | 32.8% |
| Neutral marker | 61.68 | 33.9% | 19.5% | 141.44 | 24.63 | 48.8% |
| Sign reversed | 28.83 | 12.3% | 1.6% | 56.03 | 13.00 | 70.1% |

The inherited change cost **6.89 steps** on average (95% interval for inherited minus zero −11.95 to −1.57). It gained 54.61 steps against the reversed rate and 21.76 against the marker. The 1.64-step gain against one was less clear (−.01 to 3.28). These results compare the same body to itself under a change in what it can learn. Cumulative consumption or damage alone misses when a loss occurs and whether the body can recover.

## Which families survived to be tested?

In the silent source histories the same gene mutated freely without changing behavior. We enabled it in each test life. There were 407 surviving populations with 4,529 donors. These rates cost 32.77 steps on average relative to zero. Restricting both sets to the 359 pairs in which both source populations survived gave −5.93 steps after expressed inheritance and −32.77 after silent inheritance. The paired difference was +26.84 (22.65 to 30.73), positive in all eleven fits.

The surviving members and even their numbers can differ across histories. The comparison describes the rates available after those histories. It cannot tell us what a descendant of an extinct population would have done. The [population study](brood.md) counts every starting world.

## Transfer to other conditions

Each entry is the gain in time from the inherited rate over zero, among donors whose rate was expressed in the source world. Change the test environment while keeping those donors fixed within a controller. Positive values favor the inherited rate.

| New body and supply | Immediate regulator | Latent regulator |
|---|---:|---:|
| Anchored, 30% | −6.89 [−11.95, −1.57] | −.35 [−1.56, .77] |
| Anchored, 25% | +3.21 [−.81, 6.87] | +4.32 [2.92, 6.37] |
| Anchored, 50% | −9.17 [−13.34, −4.92] | +.14 [−.09, .38] |
| Moving, 30% | −8.31 [−11.29, −5.21] | +.98 [−.34, 2.64] |
| Food moves, 30% | −13.25 [−19.39, −6.95] | +.20 [−.04, .45] |
| Anchored in 3D, 30% | −9.44 [−14.42, −4.16] | −2.28 [−3.52, −.95] |

On scarcer ground, all eleven latent fits and seven immediate fits benefited. The two regulator families arrived with different trained weights and inherited samples. The cube also changes the number of tips and actions. These are transfer measurements of whole systems.

## Check sensitivity to new starts

The CPU stream gives a different set of individual starts and disturbances for the same donors. We chose the GPU for the full study and added the CPU check after seeing the first development case. The CPU effect was −5.99 steps (−10.26 to −1.54). The sign agreed with the GPU for every follow-up fit. Both streams share families.

| Fit | Populations | Donors | GPU difference | CPU difference |
|---|---:|---:|---:|---:|
| 187106 | 46 | 595 | +6.07 | +3.70 |
| 187107 | 40 | 463 | +3.30 | +4.88 |
| 187108 | 46 | 681 | −6.39 | −7.10 |
| 187109 | 47 | 674 | −10.63 | −6.18 |
| 187110 | 41 | 493 | +2.72 | +2.79 |
| 187111 | 36 | 527 | −14.88 | −12.90 |
| 187112 | 40 | 465 | +5.01 | +1.57 |
| 187113 | 49 | 782 | −14.58 | −13.01 |
| 187114 | 49 | 733 | −16.79 | −14.99 |
| 187115 | 48 | 714 | −13.89 | −10.66 |
| 187116 | 53 | 791 | −15.70 | −14.00 |

The five development fits gave −6.26, +.83, +9.21, −11.85 and +1.21 on GPU. They are excluded above. All comparisons average donors within an occupied population, then populations within a fit, then fits equally. The pointwise intervals resample whole fits 32,768 times.

The transfer removes competitors, birth costs and age limits together. A [separate comparison](fecundity.md) measures what a parent can provide when payments and competition return.

## Reproduce

```bash
python -m alife.experiments.offspring --out results/offspring/gardens --audit
python -m alife.experiments.offspring --out results/offspring/cpu --arms immediate.anchor --audit
python -m tools.plot_offspring
```

The audits check inherited samples, outcomes, paired opening choices and summary estimates. For full regeneration replace `--audit` with `--reproduce` in both commands and add `--device cuda --capture 4` to the first.

---

**Related experiment** · [Can shorter-lived parents provide for more young?](fecundity.md)
