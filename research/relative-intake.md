# Can a body calibrate its own sense of intake?

[Artificial Life](../README.md) · [Study 76 in the research log](README.md#76--can-an-animal-tell-how-big-a-meal-really-is) · [Glossary of senses](../GLOSSARY.md#senses)

> A gain of two units in one body might register as four in another. Here an animal can compare each meal with its own recent average. We test whether that helps use an inherited rule for choosing how to feed.

**A private running average helped when a sensor changed and cost food when the sensor already had the expected scale.** After an opportunity appeared in a moving body, the average gained 19.42 food units over raw readings when the gain changed. With no gain change it lost 10.89. Both comparisons had the same direction in all 64 populations. A stationary body showed the same tradeoff.

[Design](relative-intake-design.md) · [How to use the receptor](../FRAMEWORK.md#adapt-a-private-feedback-scale) · [Raw trials and estimates](../results/relative-intake/) · [Experiment](../alife/experiments/relative_intake.py)

![Food earned with three ways to report a meal, with the effect of keeping the reference up to date in each body](../results/relative-intake/relative-intake.png)

## Two things change at once

A [stationary body](prospecting.md) can choose between two filters. A [moving body](mobile-trials.md) chooses between two steering networks. In both, the same inherited neural circuit gets a record of which option it used and a measurement of its last meal. It came from populations where a filter could improve during a life. Its 33 parameters had evolved with the original measurement scale. We transferred them without further fitting.

After 32 choices one filter became more productive or scraping began exposing food for the moving body. At that time we also changed how much food the body sensed per unit eaten. We multiplied the original reading by four, divided it by four or left it alone. This changes the report of meal 33. Choice 34 is the earliest one it can influence. A different choice can change the next actual meal.

Each body started with an empty memory. We gave it one of three ways to report the amount.

- **Raw** passes through the reading. In the mobile body the original scale is mean intake per movement divided by .03.
- **Early** reports the reading divided by the mean of meals so far, freezing that reference at meal eight.
- **Recent** makes the same calculation through meal eight. It then moves the reference one eighth of the way toward each new reading before dividing.

A zero reference gives a zero signal. These rules are designed. The reference belongs to the individual, covers all choices and is never inherited. A real increase in intake can raise the reference just as a change in sensor gain can.

## Food earned after the opportunity appeared

Each amount covers the last 32 choices. In a mobile body one choice lasts 32 movements. In a filter it lasts a single step. Compare amounts within each body.

| Body and reading | Original gain | Gain drops to ¼ | Gain rises to 4× | Mean after either change |
|---|---:|---:|---:|---:|
| Moving, raw | 87.66 | 65.92 | 32.73 | 49.32 |
| Moving, early | 65.00 | 73.36 | 44.48 | 58.92 |
| Moving, recent | 76.77 | 75.84 | 61.65 | 68.74 |
| Filter, raw | 65.23 | 56.26 | 42.90 | 49.58 |
| Filter, early | 55.05 | 57.87 | 46.14 | 52.00 |
| Filter, recent | 59.37 | 59.51 | 52.84 | 56.18 |

The **primary comparison** used the two calibrated mobile bodies and weighted the two changes equally. Updating the reference throughout life gave **+9.83 units** [8.67, 10.99] over freezing it, positive in 63 of 64 population pairs. These rules could already differ by the time the gain changed. With unchanged gain the advantage was +11.78 [9.39, 14.13]. Subtracting this earlier advantage gave **−1.95** [−5.28, 1.46]. There is little evidence that the change itself made continued updating more valuable than early calibration.

In the filter, continued updating gave +4.17 [3.72, 4.62] after a change and +4.32 [3.78, 4.85] without one. The difference was −.15 [−.90, .63].

Comparing with **raw feedback** tells us when it paid to calibrate at all. For the mobile body, recent calibration gave +19.42 [18.52, 20.29] after a change and −10.89 [−11.63, −10.16] at the original gain. For the filter those differences were +6.60 [6.01, 7.15] and −5.87 [−6.29, −5.47].

## Sampling and using the evidence

When the mobile sensor quadrupled its reading, bodies using early calibration tried the newly useful motor within twelve choices more often than bodies using recent calibration. They used it less often by the end.

| Mobile reading after a fourfold increase | Tried within 12 choices | Use in the last 8 | Food after the change |
|---|---:|---:|---:|
| Raw | 50.2% | 9.4% | 32.73 |
| Early | 76.7% | 32.0% | 44.48 |
| Recent | 56.9% | 71.5% | 61.65 |

The stationary body showed a similar split. Early and recent calibration led to trials in 81.6% and 53.9% of lives and late use in 34.8% and 68.6%. We could also force one trial at choice 33 and compare the next choice after rich and poor outcomes. With early calibration a rich meal was followed by 6.4 percentage points *less* probability of trying again. With recent calibration it was followed by 24.1 points more.

## What if the opportunity never appears?

The table gives food in the second half, averaged over both directions of the sensor change. The last mobile column covers a reversal where scraping stops exposing food. All other environmental effects in this table persist for life.

| Reporting rule | Filter stays poor | Filter stays rich | Disk stays smooth | Disk stays rough | Scraping stops working |
|---|---:|---:|---:|---:|---:|
| Raw | 23.86 | 53.30 | 21.83 | 56.88 | 20.24 |
| Early | 21.97 | 51.81 | 21.12 | 58.20 | 21.84 |
| Recent | 27.56 | 61.07 | 22.50 | 76.21 | 22.25 |

When scraping stopped working and reports quadrupled, only 9.9% of raw readers tried the other motor in the first twelve choices. With recent calibration 93.8% tried it. In the last eight decisions, use of the rough motor was 93.4% and 37.7%, respectively.

We also changed the reading **from birth**. Under a constant positive multiplier, both numerator and reference scale together. The adaptive reports stay the same in exact arithmetic. We checked this for powers of two in matched trials, including zero meals. Raw mobile readings at one quarter and four times the original scale gave 65.55 and 36.93 units when scraping began working. Recent calibration gave 76.77 at either scale. The corresponding filter amounts were 56.54, 43.13 and 59.37. This invariance is a property of the formula.

## Variation across selection histories

The four blocks each contain sixteen populations. Entries are recent minus early food after a gain change and the same comparison after subtracting the unchanging-gain result.

| Selection seed | Mobile | Mobile adjusted | Filter | Filter adjusted |
|---|---:|---:|---:|---:|
| 180101 | +11.11 | +.98 | +4.67 | +.69 |
| 180102 | +11.10 | +1.45 | +4.74 | −.30 |
| 180103 | +9.71 | −1.70 | +3.91 | −.06 |
| 180104 | +7.39 | −8.52 | +3.37 | −.92 |

We used all 16,384 newborns from the rise populations. The filter test used 16 fresh flows per individual and schedule. The moving test balanced eight shared motor pairs within each population and gave each individual one start per scenario. We ran eleven measurement conditions per body. Identical histories were checked through the first choice across all controls, through choice nine across calibrated rules, and through choice 33 for changes to the gain within each rule. Intervals use 32,768 matched resamples of 64 populations and are pointwise descriptions conditional on these motors and selection histories.

## Reproduce

The audit checks stored history fingerprints, the original circuits and all conditions, then recomputes the [filter](../results/relative-intake/filter/summary.json) and [mobile](../results/relative-intake/mobile/summary.json) estimates. Use the following commands with the published archives.

```bash
python -m alife.experiments.relative_intake --body filter --out results/relative-intake --audit
python -m alife.experiments.relative_intake --body mobile --out results/relative-intake --audit
python -m tools.plot_relative_intake
```

For a full replay replace `--audit` with `--device cuda --capture 16 --reproduce`. For fresh simulations use `--out runs/relative-intake --device cuda --capture 16` with each body. The CPU version can run without graph capture.

---

**Related experiment** · [Could a stationary feeder teach a moving animal to explore?](mobile-trials.md)
