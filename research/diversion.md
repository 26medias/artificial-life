# Will a creature turn around when its needs change?

[Study 111 in the research log](README.md#111--will-a-change-of-need-redirect-an-unprompted-trip) · [What happens on a guided trip?](heading.md) · [Test plan](diversion-design.md) · [Glossary](../GLOSSARY.md)

A creature just ate food B. It sets off toward food A. We pause it mid-trip and swap the levels in its two nutrient stores. **Now the food it needs is behind it. Will it turn back?**

Often it kept going. Across 24 brains, the creature reached the newly needed food first in **41%** of tests on a plane. When we also hid two signals about its last step for one decision, that rose to **85%**. Doing the same thing on an ordinary journey made the creature *less* likely to reach the food it needed first.

![On the same real journey, keeping the new need alone lets store B run dry. Hide the previous step for one choice and the creature refills it immediately.](../results/diversion/journey.png)

Follow the middle chart. With four units of B left, this creature spends two moves getting to A. It turns back too late. B falls to zero and only refills on move five. In the right column the creature turns back immediately. The two versions of the animal saw exactly the same history until we paused.

We picked this example to show the difference. It comes from brain 317106, the one in the [guided return illustration](heading.md). In its 79th world we paused after 16 moves. On these self-chosen trips this brain was especially prone to staying on course. It reached the newly needed food first in just 10.76% of cases.

## Let the creature choose its route

Our earlier test guided the animal through two meals, took them away and released it halfway between them. This time **each creature finds the food on its own**. The food stays available. We used all 24 of the same trained brains without further training.

Every eight moves we made two copies of the creature. One continued normally. We exchanged the two stores once in the other copy. Both then had eight moves to eat. We supplied the same random draws and physical disturbances at each step. Once those eight moves were over, only the original creature continued its life. The next comparison always started from an ordinary history.

A chance to turn back makes sense only under certain conditions. The creature must have eaten both foods at least once, be outside both feeding areas, have eaten nothing on its last move and have unequal stores. We checked these conditions **before** copying the creature. All misses count.

| Where it moved | Lives with at least one chance | Eligible moments out of 294,912 | Changed its first action | Changed any action in eight moves |
| --- | ---: | ---: | ---: | ---: |
| Plane, four commands | 4,148 of 6,144 | 114,337 (38.77%) | 29.98% | 45.19% |
| Volume, six commands | 1,188 of 6,144 | 25,776 (8.74%) | 28.61% | 48.38% |

The same network could score six possible commands in a three-dimensional body. The much smaller fraction of usable moments matters. Most lives in that setting never even offered us a chance to ask the question.

## Does it use hunger when deciding where to go?

Imagine a creature that always carries on toward A. If it needed A before the swap, one copy would be right and the other would be wrong. Scoring both copies together lets us distinguish that pattern from a change in response to the new need.

| Body and copy | Needed food first | Other food first | No meal | Score in points |
| --- | ---: | ---: | ---: | ---: |
| Plane, ordinary | 94.72% | 3.86% | 1.43% | +90.86 |
| Plane, swapped | 41.31% | 57.82% | 0.86% | −16.51 |
| Volume, ordinary | 69.73% | 21.19% | 9.04% | +48.54 |
| Volume, swapped | 50.59% | 43.99% | 5.39% | +6.60 |

The score subtracts the share reaching the other food first from the share reaching the needed food first. Eating both on the same move counts as a tie. Ties and misses contribute zero. We average the two copies for each opportunity and give each trained brain equal weight. Rounding and ties explain small differences in row totals.

Our [planned test](diversion-design.md) was the paired score on the plane. It was **+37.18 points [28.05, 45.91]**. All 24 brains had a positive score, ranging from +2.00 to +70.43. Both copies reached their respective needed food in **36.64%** of opportunities and both went to the wrong food in 0.08%. The original copy did much better than the one we surprised.

In the volume the paired score was +27.57 [21.01, 33.87]. Both copies chose correctly in 25.55% of opportunities, both incorrectly in 0.75%.

## Why keep going?

When the creature decides, its brain can tell which command it just used and how closely each possible next movement matches the last movement it sensed. We hid both signals while it scored the **first decision only**, leaving the underlying movement records intact.

![Lines for all 24 brains slope down when a recent step is hidden on ordinary trips, and up when the same signals are hidden following an unexpected swap.](../results/diversion/diversion.png)

**Every brain showed both sides of the tradeoff.** Compared with its own unchanged decisions, every brain reached the needed food less often on ordinary trips and more often after the surprise. The same pattern held in the volume. The figures below count first meals.

| Body | Ordinary, all signals | Ordinary, hide last step | Swapped, all signals | Swapped, hide last step |
| --- | ---: | ---: | ---: | ---: |
| Plane | 94.72% | 80.33% | 41.31% | 85.06% |
| Volume | 69.73% | 59.52% | 50.59% | 77.41% |

With a sudden change of need, continuing along the same path can be costly. Yet on an ordinary trip the direction the creature was traveling is a good clue to what it needs. The test shows the tradeoff for these trained brains over the next eight moves. It gives us no rule for when a creature should ignore its recent motion.

### Did turning help the body?

We took the copy with its stores swapped and forced it to follow the original eight commands. Food intake depends on the path. We could therefore compute the reserves it would have had by following that path with its new starting levels. Then we compared that with what happened when it was free to respond. We measured the **lower** of the two stores after each move and averaged over eight moves. Higher means the body kept both nutrients available more consistently.

| Body | Forced along old route | Free to respond | Gain in points | Free, also hide last step once |
| --- | ---: | ---: | ---: | ---: |
| Plane | 50.29% | 55.06% | +4.76 [3.55, 5.94] | 59.71% |
| Volume | 48.65% | 53.24% | +4.59 [3.71, 5.42] | 56.46% |

All 24 brains benefited on average in each body. A positive average can coexist with many missed turns. In this world running out temporarily is recoverable. We measured neither deaths nor reproduction.

<details>
<summary>Other checks, opportunities and approach directions</summary>

We tested each change separately, starting from identical unaltered histories. The first table gives paired scores in points.

| Information available while scoring movements | Plane | Volume |
| --- | ---: | ---: |
| All original signals | +37.18 | +27.57 |
| Both reserves always read 50% | 0 | 0 |
| Hide previous command and movement match on first choice | +66.83 | +44.40 |
| Hide directions toward both meal records throughout | +0.07 | −0.10 |

When the reserve readings were hidden the two copies made identical choices throughout. When the record directions were hidden, we kept the distances and the rest of the body’s history. Suppressing the recent step raised the paired score by 29.66 [23.89, 35.46] on the plane and 16.83 [13.89, 19.82] in the volume.

| How we counted the original opportunities | Plane | Volume |
| --- | ---: | ---: |
| Equal weight per contributing life within brain | +36.53 | +27.14 |
| Zero for every ineligible moment | +14.31 | +2.49 |
| Moving along the line joining the foods | +33.39 | +23.24 |
| Moving across that line | +51.26 | +32.48 |

A movement counted as along the line when its angle to either direction of the line was at most 45°. This covered 78.83% of eligible moments on the plane and 53.61% in the volume. This split is observational. How the creature got there, where it was and what it needed could differ. The [controlled approach test](heading.md) changed the approach itself.

</details>

## Scope and reproduction

Each brain lived in 256 fresh worlds per body for 384 moves each. The second body uses the same learned weights. The network was trained to keep its lower reserve high. The system supplied a way to add up sensed movements since each meal. It received no goal coordinates. We designed the sudden exchange of needs and the choice of which histories to test. The result concerns a creature’s **response** to a disruption. It cannot tell us whether the creature had a plan in mind.

Every brain supplied eligible moments. The 95% intervals resample 24 whole trained brains 32,768 times with seed 897201. They are descriptive and pointwise. Multiple moments in one life and different lives run by one brain share information. The pilot, 227101, is in the [records](../results/diversion/) and excluded from all estimates here. The [per-brain table](../results/diversion/scores.csv) gives counts followed by percentages and scores in points.

We used the [stored commands](../results/diversion/) and disturbances to reconstruct the motion, contacts and reserves independently of the simulation. Both position and outcome checks matched. Repeating the calculation on CPU gave the same records. The duplicate unaltered path matched throughout.

```bash
python -m unittest tests.test_diversion
python -m alife.experiments.diversion --out results/diversion --audit
python -m alife.experiments.diversion --out results/diversion --reproduce
python -m tools.plot_diversion
```

[How we copy a moving body](../alife/analysis/diversion.py) · [Training the 24 brains](heading.md#scope-and-reproduction) · [Test a navigator of your own](../PROBES.md)
