# Does a family gain more from seeing peers when other families can see them too?

[Artificial Life](../README.md) · [Study 72 in the research log](README.md#72--does-seeing-others-help-most-when-they-can-see-you-too) · [Glossary of evolution](../GLOSSARY.md#evolution)

> Seeing a neighbor may be worth more if the neighbor can react to you. We can change the view for one family and for the rest separately. Extra time alive for everyone need not give any one family a bigger share.

**Yes for time lived. The effect on competitive share was much smaller.** Restoring peer vision to one founding family added 338 decisions across its members when the other 13 families could also see. With the same steering network but the other families' vision masked, the gain was 55 decisions. The whole community lived much longer when many residents could see their peers.

[Design](companions-design.md) · [Seven follow-up estimates and all eight comparisons](../results/companions/summary.json) · [World records](../results/companions/) · [Simulation](../alife/experiments/companions.py)

![Time lived and share for one family among three kinds of companion, with the extra benefit of vision over time](../results/companions/companions.png)

## One founding position

In the [mixed competition](mixed-travel.md), a family that could see its peers tended to lose share when it started alone among 13 families selected without that sense. Changing the number of ordinary families also changed who could see the focal family. To separate those effects we now change the eyes of the focal family and its 13 companions independently.

- **Ordinary** families see local optical surfaces and use the steering network selected for time alive under [pursuit and hunger](pressures.md).
- **Masked** families have the same network. Rays hitting another small body stop there and return blank readings.
- **Adapted** families also receive blank peer readings. Their network was independently selected with this restriction in place.

All three can see the hunter when unobstructed. Their local ground receptors work in exactly the same way. Bodies compete for the same stock, can expose more food by moving over it and transfer 1.28 units of energy to a newborn. Offspring inherit the family network and optical sensitivity unchanged. No learning or mutation occurs in these trials.

We crossed the three focal conditions with all three sets of companions. The same founding position was marked in all nine versions of each world. Only the analysis used the mark. Each of the eight matched searches supplied a pair of steering networks and one short-range pursuer. We generated 512 fresh worlds per search, making 36,864 trials including the development search. Each trial lasted 768 decisions. No extinct population was replaced.

## The size of the gain

In the four ordinary and masked conditions all 14 founders used the same weights. We counted decisions made by the marked founder and all its descendants, including their last decisions. A change of sight can affect both lifespan and the number of descendants.

| Companions | Ordinary family | Masked family | Gain from seeing peers |
|---|---:|---:|---:|
| Ordinary | 547.6 | 210.0 | +337.6 |
| Masked | 160.6 | 105.9 | +54.7 |
| Adapted | 156.5 | 121.2 | +35.3 |

The planned difference between the first two gains was **+282.9 decisions** (95% interval +95.2 to +413.6). The effect grew from +1.6 decisions at step 96 to +18.6 at 192 and +125.7 at 384. The difference in births was +1.07 (+.04 to +1.70). Six of seven follow-up searches showed the extra gain in time lived. In search 105, the family gained time by losing its view of peers in both companion conditions.

How much of this was a gain relative to everyone else? In each world we divided time lived by the focal family by all time lived. The gain was 3.12 percentage points with ordinary companions and 2.50 with masked companions. Their difference was **+.62 points** (−1.04 to +1.77). A larger absolute gain in a larger population need not give the family much more of that population's total time.

## How does prior selection change the result?

When companions were ordinary, the ordinary family lived 318.1 decisions longer than an adapted family. When companions were adapted, the ordinary family lived **38.0 decisions less** (−65.9 to −4.5). The difference was +356.1 decisions (+277.4 to +437.1), and the share difference was +4.03 points (+3.08 to +4.86). Each follow-up search gave a positive difference in time.

This comparison changes inherited steering as well as vision. An adapted family can outperform the ordinary one among adapted companions even when simply masking the ordinary family's eyes is costly. The behavior of surrounding bodies can change local openings, depletion, crowding and whom the hunter catches. Nothing in the test requires a family to identify a neighbor or help it intentionally.

| Search | Gain vs mask among ordinary | Among masked | Difference | Gain vs adapted among ordinary | Among adapted | Difference |
|---|---:|---:|---:|---:|---:|---:|
| 101, development | +291 | +54 | +237 | +221 | −70 | +290 |
| 102 | +564 | +52 | +512 | +578 | +48 | +530 |
| 103 | +402 | +64 | +338 | +370 | −30 | +400 |
| 104 | +469 | +112 | +357 | +418 | −41 | +459 |
| 105 | −255 | −19 | −236 | +155 | −20 | +176 |
| 106 | +461 | +70 | +391 | +237 | −85 | +321 |
| 107 | +451 | +68 | +383 | +257 | −57 | +314 |
| 108 | +271 | +36 | +235 | +213 | −81 | +293 |

Values are rounded after calculating differences. The search prefix is 175. We had seen the mixed competitions for the first six pairs before designing this test. The last two averaged +309.1 decisions for the first difference and +303.3 for the second. Their share differences were +1.72 and +4.88 points. Intervals use 32,768 matched resamples of seven whole searches, keeping the first apart for development. These are pointwise descriptive comparisons.

## Outcomes in all nine environments

Family survival means at least one member remains at step 768. World survival means any small body remains. Shares weight each world equally. When the marked family has the same phenotype as every other family, it should have about one fourteenth of all time, or 7.14%. The three checks gave 6.94%, 7.17% and 7.04%.

| Family | Companions | Share | Family survival | Births | Intake | All decisions | World survival |
|---|---|---:|---:|---:|---:|---:|---:|
| Ordinary | Ordinary | 6.94% | 9.24% | 1.605 | 25.58 | 7,826 | 46.88% |
| Ordinary | Masked | 9.67% | 0.11% | .088 | 6.08 | 1,572 | 0.11% |
| Ordinary | Adapted | 5.74% | 0.06% | .036 | 5.86 | 2,790 | 1.12% |
| Masked | Ordinary | 3.82% | 0.73% | .450 | 8.69 | 7,458 | 44.31% |
| Masked | Masked | 7.17% | 0% | .001 | 3.45 | 1,477 | 0% |
| Masked | Adapted | 4.59% | 0.03% | .091 | 4.29 | 2,673 | 0.78% |
| Adapted | Ordinary | 4.21% | 0.25% | .311 | 9.45 | 7,426 | 43.28% |
| Adapted | Masked | 9.07% | 0% | .007 | 4.88 | 1,520 | 0% |
| Adapted | Adapted | 7.04% | 0.14% | .063 | 7.73 | 2,800 | 1.03% |

A family can lose several members in one world. The next table gives deaths per marked family by cause. Local proximity requires a living neighbor within .35 at the start of the decision. The last column additionally requires heading cosine above .90. Fractions use the marked family's decisions, including time spent alone.

| Family | Companions | Captures | Starvation | Age | Close | Close and aligned |
|---|---|---:|---:|---:|---:|---:|
| Ordinary | Ordinary | 1.434 | .856 | .0600 | 89.6% | 52.6% |
| Ordinary | Masked | .405 | .669 | .0006 | 62.2% | 31.3% |
| Ordinary | Adapted | .412 | .619 | .0036 | 60.5% | 16.0% |
| Masked | Ordinary | .641 | .789 | .0056 | 58.1% | 25.8% |
| Masked | Masked | .311 | .690 | .0000 | 40.8% | 11.0% |
| Masked | Adapted | .380 | .709 | .0017 | 37.2% | 6.9% |
| Adapted | Ordinary | .598 | .705 | .0047 | 45.8% | 14.0% |
| Adapted | Masked | .350 | .657 | .0000 | 30.9% | 6.2% |
| Adapted | Adapted | .520 | .538 | .0033 | 53.5% | 8.7% |

The closest local travel and greatest food intake both occurred when all families could see. In a [separate intervention](openings.md) without births, 40.3% of intake under ordinary vision depended on ground opened earlier by others.

## Reproduce

The CPU audit checks all nine treatments against the corresponding steering networks and matched founder assignments. It verifies population and energy accounting and recomputes the estimates and intervals.

```bash
python -m alife.experiments.companions --root results/pressures/policies --out results/companions --audit
python -m tools.plot_companions
python -m unittest tests.test_companions
```

Run `python -m alife.experiments.companions --root results/pressures/policies --device cuda` for fresh simulations. The archived runs used PyTorch 2.7.1 with CUDA 12.6. On compatible hardware, add `--out results/companions --reproduce` for trajectory comparisons.

---

**Related experiment** · [Are animals following each other’s tracks to find food?](openings.md)
