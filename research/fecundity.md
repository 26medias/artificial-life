# Can learning help a parent provide for more offspring even when it shortens life?

[Artificial Life](../README.md) · [Study 86 in the research log](README.md#86--can-shorter-lived-parents-provide-for-more-young) · [Glossary of evolution](../GLOSSARY.md#evolution)

> A long life and a large family are different outcomes. Here a parent has to pay for each newborn out of its own reserves. The young leave immediately so we can count what a parent can afford before any children start competing with it.

**Yes. Alone at 30% replenishment, a learner provided for 4.90 potential offspring instead of 4.13, while living 8.53 steps less.** In the main comparison with eleven competitors, learning raised transfers from 2.71 to 3.94 with little change in time alive. This experiment measures the ability to pay. No offspring remain to feed, compete or reproduce.

[Design](fecundity-design.md) · [Settlement](../alife/habitats/brood.py) · [Experiment](../alife/experiments/fecundity.py) · [All fits](../results/fecundity/summary.json)

![The gain in complete transfers, the difference in lifespan and the effect of measuring outflow vary with the supply of food and the presence of competitors.](../results/fecundity/fecundity.png)

## One parent, matched circumstances

[Earlier populations](brood.md) evolved a tendency to update private motor preferences. On [fresh ground](offspring.md), using those inherited rates could shorten a solitary life. We tested whether learning can improve a different outcome, the ability to provide a full endowment.

We set the focal individual's learning coefficient to one or zero, using the same trained immediate controller in both cases. This bypasses inheritance and tests every starting world. In shared worlds eleven neighbors with fixed motor weights can use the same food. Each resident is anchored and starts with eight units in each of two stores. Starting on its twelfth decision, a survivor with at least ten in each store pays five of each. No dead resident is replaced.

The **main difference was +1.235 complete transfers** per starting focal individual (95% interval .761 to 1.704). Eight of nine follow-up fits gained. The fraction making at least one transfer rose 5.95 percentage points (3.9 to 7.8). Payments after the first accounted for the other 1.176 transfers (.715 to 1.632). These means include individuals who died before maturity.

| 30% supply | At least one transfer | Later transfers | Total | Time alive | Food | Damage |
|---|---:|---:|---:|---:|---:|---:|
| Shared, fixed | 34.3% | 2.364 | 2.707 | 64.86 | 140.64 | 27.59 |
| Shared, learner | 40.3% | 3.539 | 3.942 | 65.03 | 149.93 | 27.43 |
| Shared, learner measuring outflow | 40.3% | 4.183 | 4.586 | 66.60 | 158.64 | 29.67 |
| Alone, fixed | 46.3% | 3.670 | 4.133 | 81.62 | 183.27 | 35.24 |
| Alone, learner | 47.7% | 4.421 | 4.898 | 73.09 | 174.27 | 31.13 |
| Alone, learner measuring outflow | 47.7% | 5.308 | 5.786 | 75.05 | 186.35 | 33.55 |

## Living longer and paying more can come apart

In the shared setting the difference in time alive was +.17 steps (−3.71 to 4.41). Alone the gain was +.766 transfers (.070 to 1.469) with **−8.53 steps** (−14.29 to −2.02). Adding competitors increased the effect of learning on the number of transfers by .47 (.19 to .76) and on time alive by 8.71 (5.85 to 11.56). That comparison concerns the *gain from learning*. Both parents still made fewer transfers when sharing the surface.

| Cause of death | Shared, fixed | Shared, learner | Alone, fixed | Alone, learner |
|---|---:|---:|---:|---:|
| Energy exhausted | 51.9% | 49.3% | 31.3% | 36.7% |
| Integrity exhausted | 14.5% | 18.7% | 23.0% | 27.0% |
| Lifespan limit | 33.6% | 32.0% | 45.7% | 36.3% |

With transfers disabled for every resident, shared fixed and learning bodies lived 67.17 and 68.55 steps. Alone the corresponding lifetimes were 83.44 and 77.98. Part of the solitary cost of learning was present even without payments. This intervention also changes the resources available to neighbors later in the trial.

## What belongs in the update?

A payment removes ten units from the scalar used by the learner. In the adjusted condition we added back the measured outflow only when updating private preferences and their baseline. The parent still pays in full, feels its actual reserves and starts the next comparison from those actual values. This is a designed change to the learning signal. The first payment must agree, since the change cannot act before it.

Including outflow added another .643 transfers in the shared setting (.444 to .806) and .887 in solitude (.703 to 1.061). The adjusted parent also lived 1.56 and 1.96 steps longer than the ordinary learner respectively. The [next study](valuation-design.md) lets the weights on both reserves and the export change through inheritance.

| Supply and competition | More transfers from learning, immediate | Time gained | Extra transfers with adjustment | More transfers from learning, latent | Time gained | Extra transfers with adjustment |
|---|---:|---:|---:|---:|---:|---:|
| 25%, shared | +1.07 | +7.56 | +.89 | +.74 | +9.13 | +.92 |
| 30%, shared | +1.24 | +.17 | +.64 | +.91 | +1.72 | +1.02 |
| 50%, shared | −.19 | −3.84 | +.37 | −.77 | −1.02 | +1.10 |
| 25%, alone | +1.04 | −.32 | +1.27 | +.75 | +4.79 | +1.22 |
| 30%, alone | +.77 | −8.53 | +.89 | +.87 | −1.10 | +1.34 |
| 50%, alone | −.73 | −5.77 | +.44 | −1.27 | −.13 | +1.11 |

The ordinary learning effect on transfers shrank by 1.43 (−2.05 to −.84 for the signed change) between 30% and 50% supply with the immediate controller and shared ground. A private learner that helps on limited ground can lose that advantage at higher supply. The current test cannot establish why a gene spread in any one population.

## Reproduce

Each fit used 256 matched worlds, with no selection of parents by success. The seven development differences for the main contrast were 1.05, 1.62, 1.70, .94, .77, 1.02 and 1.21 transfers (seeds 187101–187105 and 187109–187110). The nine follow-ups gave 2.00, 2.51, .86, 1.51, 1.34, .45, 1.51, .98 and −.03 in increasing seed order. Pointwise intervals use 32,768 resamples of whole follow-up fits.

```bash
python -m alife.experiments.fecundity --out results/fecundity --audit
python -m tools.plot_fecundity
```

The CPU audit checks the records of meals, transfers, eligibility and death, verifies the paired decisions and computes the contrasts again. For the complete simulations replace `--audit` with `--reproduce --device cuda --capture 4`.

---

**Related experiment** · [Can evolution change what counts as a reward?](valuation.md)
