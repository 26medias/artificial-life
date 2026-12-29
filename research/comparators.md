# What does it take to find the same food twice?

[Study 109 in the research log](README.md#109--does-a-navigator-need-help-keeping-track-of-its-steps) · [Test plan](comparators-design.md) · [Glossary](../GLOSSARY.md#brains-and-memory) · [Scores for each brain](../results/comparators/scores.csv)

The first animal found one food on move eight and the other on move thirteen. The last animal went **549 moves without eating**. If you had to pick a brain to keep your creature fed, which one would you choose?

![Four creatures leave the same point. The first reaches both foods almost immediately but takes only seven meals in all. The fourth misses them for 549 moves, then collects 46 meals.](../results/comparators/journey.png)

The small marks underneath each map tell the rest of the story. Each mark means a meal from one of the two colored sources. The animal on the left never ate again after move 330. Once the one on the right found food it returned over and over, eating **23 times at each source**. This is the first world in our first follow-up set, 227102. Every map uses the same scale. A body can run out of a nutrient and recover in this test.

The biggest advantage in the wider study came from giving the brain a way to keep track of **which direction it had traveled since each meal**. Being able to tell how far away a meal was made little difference on its own.

## What we built into each brain

Imagine eating, moving three steps east and four north. A running record of those steps makes it possible to tell that the meal was about five steps away. If the record also keeps its direction, a brain can distinguish a step back west from another step east.

Our creatures start without a map. A sensor measures each movement with some error. The direction each of four commands actually moves the creature depends on the wiring of that particular body. A movement can also be nudged off course.

| Brain | What happens after a meal | Adjustable weights |
| --- | --- | ---: |
| Current inputs | Two layers turn the latest readings and last command into a choice. There is no other private state in this network. | 6,773 |
| Recurrent | A neural network can save a summary of the past in 39 numbers. It learns what to keep during training. | 6,752 |
| Distances only | We supply a running estimate of how far each meal is from the body and how each command moves it. The network can use the last movement and slow internal signals too. | 6,774 |
| Distance + direction | The same system can also tell how well each possible next step lines up with the motion it has accumulated since each meal. | 6,774 |

The last two systems have the same initial weights for each training run. We set just two inputs per possible command to zero for the distances-only brain throughout training and testing. Both start a record when a movement delivers food. It measures from the **end of that move**, which can be a little beyond the source.

All four get the same kinds of raw evidence. A shared sensory network turns twelve measurements of local chemistry into five numbers. The body also senses its two nutrient levels, two signals for food received, and the last movement along two axes. No policy gets the coordinates of either food. Training rewards keeping the **lower** of the two nutrient stores high. Visiting one source over and over leaves the other store empty.

## How often could they keep eating?

We trained each brain on an open plane with one source of each food. Then we gave it 96 new worlds and 768 movements in each one. We ran this comparison with eleven independent sets of brains and kept every starting world, even those where the creature never found either food.

![Across eleven training runs, the brain with both distance and direction finds both foods in about 72% of lives. Late in the test the lower store averages 44% of capacity, compared with less than 0.04% for each other trained brain.](../results/comparators/comparators.png)

| Brain | Ever ate both | Ate both in second half | Time with both stores positive | Mean lower store |
| --- | ---: | ---: | ---: | ---: |
| Distance + direction | **72.35%** | **72.35%** | **68.45%** | **43.965%** |
| Distances only | 33.43% | 4.36% | 0.09% | 0.032% |
| Recurrent | 25.95% | 2.08% | 0.04% | 0.013% |
| Current inputs | 23.01% | 2.46% | 0.07% | 0.027% |
| Random commands | 32.48% | 6.34% | 0.12% | 0.042% |

The last two columns average movements 385 through 768. Each store lasts 16 moves from full to empty. To calculate the last column, take the smaller store on every step, then average. A full store of one nutrient cannot compensate for the absence of the other.

Our [planned comparison](comparators-design.md) was the brain with distance and direction against the recurrent brain. The average difference in the lower store was **43.95 percentage points**, with a descriptive 95% interval from **41.58 to 46.46**. All eleven pairs favored the first design. The smallest difference was 37.90 points.

The closer comparison is with the brain that retained only distances. The gap there was 43.93 points [41.56, 46.45]. This isolates the benefit of making the two directional comparisons available throughout learning and use. It still leaves open whether they help the network discover a strategy, execute it or both.

The other trained systems did worse than random commands on some measures. That matters. The training procedure we used gave them trouble on this task.

## What if each food has many copies?

On repeating ground a body can reach a fresh copy of a food by continuing straight. We tested all four brains on that ground too, and trained a second set there from the same initial weights. A creature trained with just two sources could sometimes do even better once the world was full of copies. The reverse was much harder.

<details>
<summary>All four combinations of training and test ground</summary>

Each cell gives **ever ate both / time with both stores positive / mean lower store**, all in percent. The last two numbers use only the second half of the test. The [table of individual runs](../results/comparators/scores.csv) also gives the fraction that ate both foods in the second half.

| Trained on | Brain | Tested with one of each | Tested with many copies |
| --- | --- | ---: | ---: |
| One of each | Distance + direction | 72.35 / 68.45 / 43.965 | 100 / 96.73 / 62.566 |
| One of each | Distances only | 33.43 / 0.09 / 0.032 | 100 / 9.45 / 3.399 |
| One of each | Recurrent | 25.95 / 0.04 / 0.013 | 100 / 7.47 / 2.617 |
| One of each | Current inputs | 23.01 / 0.07 / 0.027 | 100 / 8.41 / 3.023 |
| Repeating | Distance + direction | 20.83 / 1.76 / 1.096 | 100 / 34.34 / 17.277 |
| Repeating | Distances only | 8.14 / 0.01 / 0.004 | 100 / 21.03 / 8.826 |
| Repeating | Recurrent | 1.33 / 0 / 0 | 99.62 / 17.25 / 6.583 |
| Repeating | Current inputs | 0.95 / 0 / 0 | 98.96 / 17.89 / 6.886 |
| No training | Random commands | 32.48 / 0.12 / 0.042 | 100 / 7.04 / 2.425 |

This comparison changes both the density and repetition of the food. [Follow the paths across the boundaries](tiles.md) to see where the later meals came from.

</details>

## Could hunger redirect a return?

There is another shortcut. With both reserves draining at the same rate, going back to whichever meal happened longer ago can work. To separate that from reacting to hunger, we [guided the creatures through two meals](sites.md), took away the food and made one nutrient scarce at a time. We asked which former meal site the body reached first. The score in points is the percentage of correct returns minus the percentage of wrong returns. Missing both contributes zero.

| Training | Brain | Sites straight across | Sites on a diagonal |
| --- | --- | ---: | ---: |
| One of each | Distance + direction | +42.39 | +55.30 |
| One of each | Distances only | −0.16 | +0.04 |
| One of each | Recurrent | +0.07 | +0.11 |
| One of each | Current inputs | 0 | 0 |
| Repeating | Distance + direction | +0.66 | +0.26 |
| Repeating | Distances only | 0 | 0 |
| Repeating | Recurrent | −0.01 | −0.05 |
| Repeating | Current inputs | 0 | 0 |

A zero can mean very different things. The distances-only brain trained on repeating food reached a site every time on the straight test, choosing the wrong one half the time. On the diagonal it missed both sites every time. Hiding the current reserves gave zero for all brains in both layouts. Each training run used 512 new situations per layout, with both assignments of food to sites and both possible shortages.

Even among the brains with a strong feeding advantage, five of eleven trained with single sources scored zero on the straight arrangement. [Change the direction of arrival](heading.md) and an ability to respond to hunger becomes easier to see. [Interrupt an unprompted trip](diversion.md) to find out how often that helps.

## What the comparison leaves open

The architecture with direction includes a hand-built calculation called **path integration**. It adds sensed movements over time. The comparison shows its value in this training setup. We cannot infer that a recurrent network could never learn the same calculation. We used one choice of network size, reward and training settings. Similar numbers of adjustable weights do not give the systems equal computation or equal difficulty in learning. The distance-only version even counts the unused input weights.

The motion sensors have stable axes. The food stays put. The animals neither die nor compete. The study says little about animals that have to survive while first exploring, navigate moving landmarks or cope with drifting senses.

## How to reproduce this study

We reused the [two original sets of trained brains with directional comparisons](homing.md) and trained three alternatives under both supply conditions. There were 600 batches of 192 lives with 192 movements for each fit. Training used the same actor–critic update and random draw schedule across systems. The estimates exclude the [development run](comparators-design.md#development-check), 227101, and weight 227102 through 227112 equally. Intervals use 32,768 paired resamples of these eleven runs with seed 877201 and are pointwise.

We reran all 72 new training jobs on the original GPU. Each produced the same saved weights and optimization history. A second evaluation with all four designs reproduced the decision records and summary statistics. Repeating a calculation checks reproducibility. The evidence across different starts still comes from the eleven follow-ups.

The choice records include the instructions sent to each body. The [audit](../alife/analysis/comparators.py) reconstructs the paths, food contacts and nutrient levels on CPU. It checks movement across supply conditions up to and including the first extra meal and checks all six choices when current need is hidden. Each run uses new worlds seeded 730,000 above its training seed for free movement, 740,000 above for straight returns and 741,000 above for diagonal returns.

```bash
python -m unittest tests.test_comparators
python -m alife.experiments.comparators --out results/comparators/policies --audit
python -m alife.experiments.evaluate_comparators --out results/comparators/evaluation --audit
python -m tools.plot_comparators
```

For a fresh run use the existing [encoders](../results/routes/), [single-source weights](../results/homing/policies/) and [repeating weights](../results/odometry/policies/). To repeat the published computation on the original GPU setup, set `p=results/comparators` and add `--reproduce` to both experiment commands. GPU and CPU runs can generate different worlds from the same seed. Compare saved commands for a cross-device audit.

```bash
p=runs/comparators
python -m alife.experiments.comparators --out "$p/policies" --device cuda --graph
python -m alife.experiments.evaluate_comparators --out "$p/evaluation" --policies "$p/policies" --device cuda --capture 4
python -m tools.plot_comparators --root "$p"
```

[Recurrent and feedforward code](../alife/neural/comparators.py) · [Movement records](../alife/neural/odometry.py) · [Learning curves](../results/comparators/policies/) · [Recorded decisions](../results/comparators/evaluation/)
