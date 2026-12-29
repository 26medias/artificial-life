# Does a body need to notice a change before trying another action?

[Artificial Life](../README.md) · [Study 69 in the research log](README.md#69--how-would-you-know-its-time-to-try-something-new) · [Glossary of learning](../GLOSSARY.md#learning)

> Imagine your usual meal gets smaller. That gives you a reason to try something else. Now imagine the food you never eat has improved. Could your usual meal tell you that? Here we watch how long it takes an animal to try the alternative.

When scraping stopped exposing food, the probability of trying the other motor within twelve decisions rose from **0.25% to nearly 100%**. When scraping *started* exposing food, it went from **42.74% to 43.00%**. A change that hurts an established routine can announce itself through a smaller meal. A new opportunity for a different routine may give very little warning.

[Design](departure-design.md) · [Transfer study](transfer-choice.md) · [Measurements](../results/departure/summary.json) · [First departure calculation](../alife/analysis/departure.py)

![The chance of trying another option rose sharply after the loss of a usable nutrient or the loss of scraping, and barely changed when scraping started](../results/departure/departure.png)

## Two futures of one body

We took the same eight [selectors](../alife/neural/choices.py) trained with a stationary body. At each decision a small network updates four concentrations per option using the last three records of which option the body used and what it ate. The selector has no clock, world label, signal of change or description of the alternatives. Local measurements still drive its selected motor.

After 20 free choices, each body faced two futures with the same physical disturbances. The reference option is fixed by the experiment. A departure means using **any other option at least once after the checkpoint**, even when the last choice before it was different.

| Body | Reference option | Unchanged future | Changed future |
|---|---|---|---|
| Stationary, three filters | Filter for the initially usable band | Same nutrient | Next nutrient becomes usable |
| Moving, two steering networks | Rough-trained motor | Scraping works | Scraping stops |
| Moving, two steering networks | Smooth-trained motor | Scraping has no effect | Scraping starts |

In both futures we forced the reference option for 60 decisions. It kept responding to what the body sensed, opening a valve every tick or steering for 32 ticks at a time. The selector still updated from the option actually used and the intake the body received. We recorded the probability it assigned to staying at each new decision.

For one particular body and fixed physical disturbances, the probability of staying through decision `n` is the product of those first `n` probabilities. All possible draws that keep choosing this option produce the same history up to the first departure. This lets us integrate over the choice draws without estimating a rare event from a few lucky samples. We averaged **individual products** across bodies. The calculation assumes independent uniform draws that can only affect future experience through the selected option.

We also predicted the first departure using the actual draw sequence and let the body act freely for twelve decisions. The predicted time or absence of a departure, commands and outcomes up to the preceding movement, and probabilities at the decisive choice agreed in **all 12,288 checks**. These include the development fit, three cases and both branches of each of 256 starting lives per fit. A departure ends this calculation for that body. It cannot predict what happens after trying the alternative.

## Which changes trigger a trial?

These averages give equal weight to the seven follow-up fits. Each comparison uses 1,792 starting lives. The first free choice must be identical across futures since it uses the final meal from before the change.

| Physical change | Trial by 12 if unchanged | Trial by 12 if changed | Difference in percentage points | 95% interval | Actual counts, unchanged → changed |
|---|---:|---:|---:|---:|---:|
| Usable nutrient changes | 24.65% | 90.70% | +66.05 | +60.64 to +70.39 | 442 → 1,627 |
| Scraping stops | .25% | 100.00% | +99.75 | +99.57 to +99.91 | 6 → 1,792 |
| Scraping starts, primary | 42.74% | 43.00% | +.27 | −.09 to +.80 | 767 → 774 |

The strongest switch took several decisions. After scraping stopped, the chance of a trial was .51% by the second decision, 59.4% by the third and 97.1% by the fourth. By decision 60 the chance was still only 1.08% when scraping kept working.

When scraping started, every controlled history had at least one intake reading differing by more than .01 in selector units by decision 12. At the twelfth decision itself, the mean absolute reading difference was .036, compared with 2.481 after scraping stopped. Small differences in intake sometimes mattered to an individual. For 45.6% of histories, at least one single-decision probability of staying differed by over one percentage point. The mean **absolute** change in the probability of trying by decision 12 was 1.66 points [.41, 3.39]. Changes in opposite directions partly canceled. The .01 thresholds are extra descriptive checks for numerical size.

By decision 60 the corresponding signed difference was −.27 points [−.61, −.03]. The small estimate changed sign, with meaningfully different trial rates across fits under both physical conditions.

## Trying even when the world stays the same

Replay the actual past choices and intake and the entire reference path through alternatives. A direct network reads three records without accumulating concentrations. Two tests halve intake reports to the pool network, either throughout its history or beginning with the first meal *earned* after the physical change. The second intervention leaves the first new choice untouched.

| Rule | Smooth stays smooth | Scraping starts | Scraping keeps working | Scraping stops |
|---|---:|---:|---:|---:|
| Pool network | 42.74% | 43.00% | .25% | 100.00% |
| Direct network | 100.00% | 100.00% | .04% | 100.00% |
| Half readings throughout | 99.97% | 99.97% | .15% | 99.97% |
| Half future meals only | 99.95% | 99.96% | 14.17% | 100.00% |

Entries are probabilities of at least one trial by decision 12. On the smooth history, the direct network already assigns **75.2%** probability to trying the other motor on decision one, before receiving any new evidence. It also retains a strong tendency to stay when scraping keeps paying off. Halving future readings makes an otherwise profitable routine look worse, sometimes provoking a switch even when nothing physical changes.

These are comparisons given the same past, which the pool network generated. The [earlier test](transfer-choice.md) let each selector create its own past. Together the results suggest that trying an alternative under modest returns can help discover a new opportunity without recognizing a change in advance. We have not established that this tendency is beneficial under a different cost of exploration or acquired specifically for that purpose.

## Seven follow-up fits, very different routines

For the primary test, the variation across networks was much larger than the effect of changing the disk. Each row compares the same 256 lives. The difference and mean absolute change are in percentage points by decision twelve.

| Fit | Stays smooth | Scraping starts | Difference | Absolute change | Trial by 60 after start |
|---|---:|---:|---:|---:|---:|
| 178101, development | 2.72% | 2.74% | +.015 | .195 | 4.96% |
| 178102 | .99% | .93% | −.056 | .227 | 3.26% |
| 178103 | 76.81% | 76.54% | −.264 | 6.430 | 100.00% |
| 178104 | 2.96% | 2.92% | −.035 | .348 | 7.72% |
| 178105 | 98.64% | 99.08% | +.434 | .581 | 100.00% |
| 178106 | 3.42% | 3.41% | −.008 | .282 | 6.73% |
| 178107 | 96.08% | 97.83% | +1.748 | 2.794 | 100.00% |
| 178108 | 20.27% | 20.31% | +.037 | .965 | 49.38% |

The first pair was used in earlier development. Across the other seven, each selector is paired with a different pair of steering networks and fresh worlds. Descriptive intervals use 32,768 matched resamples of whole pairs. They describe variation among these combinations. They cannot tell us which component caused the variation. Controlled histories are interventions. They answer a question about what evidence a particular routine supplies, without assuming an individual would have followed that routine for 60 decisions.

## Reproduce

Use the [CPU environment](../README.md#reproduce) with the saved [selectors](../results/transfer-choice/policies/) and [steering networks](../results/abrasion/policies/). The audit reconstructs private probabilities, checks credit and choice against draws, and recomputes the estimates. The full reproduction reruns the physical trajectories. Omit `--out results/departure` and replace `--reproduce` with `--resume` to run in a separate directory.

```bash
python -m alife.experiments.first_use --out results/departure --audit
python -m alife.experiments.first_use --out results/departure --reproduce
python -m tools.plot_departure
python -m unittest tests.test_departure tests.test_first_use
```

The [implementation](../alife/experiments/first_use.py) stores option probabilities followed by executed index, report and actual meal for each body at every decision. Both possible futures begin from one physical checkpoint. The [analysis helper](../alife/analysis/departure.py) accepts any number of discrete options. The probability calculation uses continuous uniform interval widths with the stored cumulative boundaries. The exact draw check uses the simulator's own finite precision.

A second CPU simulation reproduced all stored histories and the summary for all eight fits. Both runs used the same checkpoints and random draws. This checks repeatability and adds no independent observations.

---

**Related experiment** · [Can evolution favor trying a poor option again?](prospecting.md)
