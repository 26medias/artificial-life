# Can the same brain learn to feed without repeating sources?

[Artificial Life](../README.md) · [Study 104 in the research log](README.md#104--what-if-theres-only-one-place-to-get-each-food) · [Glossary of learning](../GLOSSARY.md#learning)

> With repeating supplies a straight path might lead to another meal. With only one source of each food the animal may have to turn back. We keep the kind of brain and change where it gets to practice feeding.

**Yes, for this movement system.** From the same eleven starting points, training with one source of each nutrient raised the mean lower store on a fresh plane from **1.19% to 44.13%** of capacity. Every pair improved. Surprisingly, the new policies also did better when we restored the repeating sources.

[Design and development](homing-design.md) · [All training curves and weights](../results/homing/policies/) · [Movements and measurements](../results/homing/evaluation/) · [Earlier training](odometry.md)

![Every follow-up retained a larger reserve after training with one source per nutrient. Erasing directional projections during testing reduced late reserves almost to zero.](../results/homing/homing.png)

## One change during training

In an [earlier test](tiles.md) many apparently successful foragers kept taking meals from different copies of the same nutrient. What if each nutrient had only one source throughout training?

We trained a second policy from each original initialization. At birth we kept only the source of each nutrient nearest the starting point. These two sites stayed fixed on unbounded ground for the entire life. The chemical field still repeated. A familiar smell could occur far from anything edible. In the comparison all copies remained edible.

All other inputs to training matched, including sensory encoders, motor wiring, initial positions, underlying fields, disturbances and action quantiles by time. The same quantiles can yield different actions once the policies diverge. Each network trained for 600 batches of 192 fresh lives of 192 movements. Entering a source fills its associated reserve. Staying inside offers no more. Each movement consumes 1/16 of both stores. Empty bodies continue moving. The training signal was .1 times the lower store.

The [brain](../alife/neural/odometry.py) has no location input. It measures movement with noise in stable sensory axes and learns a private average displacement for each command. A separate accumulator for each nutrient starts at the endpoint of the last movement that delivered it. The network sees projections from the command estimates onto the accumulated displacements. Calibration, accumulation and these comparisons are **designed**. The neural regulator, score for each possible command and value prediction are trained. The weights do not change in a test life.

## Test with both supplies

Run each policy for 768 movements in 96 fresh worlds per fit and body. Training used disturbed planes with four commands. The transfer uses three dimensions and six commands. The motor's axes and command labels vary by individual. The two bodies have different geometries and source spacings. Both experience disturbances and motion measurement error.

We count every life. **Ever both** means that a body received both nutrients at least once. **Late both** requires receipt of each in the second half. **Time supplied** is the share of movements in that half when both reserves were strictly positive. The **lower store** is the mean of the smaller reserve at each movement in that half. A single encounter need not sustain either reserve for long.

| Test ground | Training | Ever both | Late both | Time supplied | Lower store |
|---|---|---:|---:|---:|---:|
| Fixed plane | Fixed | 72.06% | 72.06% | 68.35% | 44.13% |
| Fixed plane | Repeated | 20.74% | 4.17% | 1.86% | 1.19% |
| Fixed volume | Fixed | 25.47% | 25.19% | 19.52% | 13.55% |
| Fixed volume | Repeated | 6.63% | 1.23% | 0.04% | 0.02% |
| Repeated plane | Fixed | 100% | 100% | 96.67% | 63.16% |
| Repeated plane | Repeated | 100% | 99.91% | 35.42% | 18.24% |
| Repeated volume | Fixed | 100% | 99.72% | 78.54% | 53.96% |
| Repeated volume | Repeated | 100% | 99.05% | 13.80% | 6.92% |

The **primary difference** in lower store on the fixed plane was **+42.94 percentage points**, with a descriptive 95% interval of **[40.12, 45.81]**. On the fixed volume the difference was +13.53 [8.85, 18.54]. On a repeated plane it was +44.91 [33.55, 53.50] and on a repeated volume +47.04 [39.55, 54.26]. All eleven paired differences were positive in each of these tests. On the repeating grounds every individual found both supplies at some point. How often it could eat again separated the methods.

## Did they use the movement record?

Leave calibration and measurement intact. Remove only the two projections onto the displacements since intake. The brain can still use the estimated lengths, last movement, intake pulses, chemistry, reserves and its recurrent regulator. Also try reversing the sign of both projections or choosing movements uniformly. The table uses **fixed training and fixed ground**.

| Body | Movement condition | Ever both | Late both | Time supplied | Lower store |
|---|---|---:|---:|---:|---:|
| Plane | Intact | 72.06% | 72.06% | 68.350% | 44.133% |
| Plane | Erase | 8.14% | 0.85% | 0.016% | 0.006% |
| Plane | Reverse | 4.36% | 0.09% | 0.002% | 0.001% |
| Plane | Uniform | 36.55% | 5.40% | 0.084% | 0.028% |
| Volume | Intact | 25.47% | 25.19% | 19.520% | 13.549% |
| Volume | Erase | 2.84% | 0% | 0% | 0% |
| Volume | Reverse | 1.70% | 0% | 0% | 0% |
| Volume | Uniform | 7.01% | 0.09% | 0.001% | <0.001% |

After erasure even discovery suffered. Random movement found both nutrients more often than the impaired policies but seldom kept both reserves positive. The intervention changes all subsequent experience. It tests whether these **fitted policies** depend on the features. Training from birth without them is a [separate comparison](comparators-design.md).

## Every start

Values are late lower stores on the fixed grounds in percent of capacity. The first row was used in development and excluded from the reported estimates. Values rounded to zero can include small positive measurements.

| Start | Repeated → plane | Fixed → plane | Repeated → volume | Fixed → volume |
|---|---:|---:|---:|---:|
| 227101, development | 9.07 | 50.44 | 0.00 | 26.37 |
| 227102 | 0.12 | 43.14 | 0.05 | 10.53 |
| 227103 | 0.04 | 49.10 | 0.00 | 16.51 |
| 227104 | 0.00 | 45.62 | 0.00 | 3.87 |
| 227105 | 0.00 | 44.16 | 0.00 | 17.02 |
| 227106 | 0.04 | 41.40 | 0.00 | 7.87 |
| 227107 | 0.00 | 43.10 | 0.00 | 9.81 |
| 227108 | 0.00 | 40.72 | 0.00 | 4.02 |
| 227109 | 0.00 | 51.96 | 0.00 | 23.07 |
| 227110 | 0.06 | 36.38 | 0.13 | 5.17 |
| 227111 | 0.00 | 42.65 | 0.00 | 21.34 |
| 227112 | 12.85 | 47.24 | 0.00 | 29.83 |

One reason for caution is that both reserves empty at the same rate. After the body has eaten both nutrients, returning to the older meal may work even if it never consults current need. A [follow-up test](sites.md) changes which nutrient is needed at the same release point and measures where the body moves when no meal is available.

## Scope and reproduction

This is a change in training distribution, including source density and the cost of wandering. It does not isolate any one of those changes. The unbounded test measures maintenance of stores, with no death, reproduction or competing animals. Transfer to a volume was partial. The shared motor scorer can operate on six commands but most individuals there never reached both fixed sources. We knew the earlier fits before planning this study. The 95% intervals resample the eleven follow-up pairs 32,768 times and are pointwise. Comparisons outside the primary one are secondary.

The [audit](../alife/analysis/homing.py) reconstructs movements and intakes in unwrapped coordinates and checks matching through the first missing intake. Uniform commands matched everywhere. Erasing or reversing projections preserved decisions through the first step after intake, before a nonzero displacement could be used. We repeated all training and evaluations on the original GPU.

```bash
python -m unittest tests.test_homing
python -m alife.experiments.homing --out results/homing/policies --audit
python -m alife.experiments.evaluate_homing --out results/homing/evaluation --audit
python -m tools.plot_homing
```

To generate a fresh comparison use the published [sensory encoders](../results/routes/) and [repeated policies](../results/odometry/policies/), or [fit the repeated policies](odometry.md#reproduce). Change `p` to `results/homing` and add `--reproduce` to both experiment commands for exact replay on the original stack.

```bash
p=runs/homing
python -m alife.experiments.homing --out "$p/policies" --device cuda --graph
python -m alife.experiments.evaluate_homing --out "$p/evaluation" --policies "$p/policies" --device cuda --capture 4
python -m tools.plot_homing --root "$p"
```

---

**Related experiment** · [Can hunger change which place an animal revisits?](sites.md)
