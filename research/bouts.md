# A feeding habit was easier to acquire than to give up

[Artificial Life](../README.md) · [Study 67 in the research log](README.md#67--is-a-useful-habit-hard-to-give-up) · [Glossary of learning](../GLOSSARY.md#learning)

> This animal has two ways of steering. One is good at pushing a disk. The disk can stop scraping up food without any visible change. The animal has to decide which skill to use based on what it ate.

**Two feeding intervals to favor the pushing motor, 34 to stop favoring it.** A moving body learned how often to use each of two steering networks. One network was especially effective at pushing a disk that exposed food. We changed whether the disk did that work, with no change in its appearance or mass. When scraping became useful, the mean preference for that motor passed 50% after two 32-tick feeding intervals. When scraping stopped, it took 34 intervals to fall below 50%.

Updating a preference let the body eat more than freezing the old preference. It also beat random choice. Over a lifetime, always using the motor trained on rough disks still yielded **6.10 more units** on average. The two steering skills came from [prior selection](abrasion.md). Only their use changed during life.

[Experiment design](bouts-design.md) · [Run a branch on CPU](../FRAMEWORK.md#learn-when-to-use-an-inherited-motor) · [All measurements](../results/bouts/) · [How the weights changed](#why-was-the-decline-slow)

![Probability of choosing the rough-trained motor fell slowly after a loss and rose quickly after a gain. Over a lifetime the rough motor alone beat the learner in both orders.](../results/bouts/bouts.png)

## What can the body learn?

Each individual starts with two fixed steering networks, one selected with a scraping disk and the other with a smooth one. Both map optical rays and local surface measurements to a turn. Both can make contact. The rough-trained network typically pushes the disk along a trail. A separate [private learner](../alife/neural/repertoire.py) starts with no preference. It samples a network every 32 ticks, a period we call a bout. The chosen network continues steering from fresh measurements every tick.

At the next choice the learner gets one bodily reading, the mean food taken per tick in the preceding bout divided by .03. It adjusts two preference weights and a value prediction. The learner has no reading of roughness, no signal that something changed and no estimate supplied for the motor it did not use. The update rule and decision period were programmed. There are no births or deaths here.

Start with 20 bouts under one condition. Copy the body, disk, memory, momentum and depleted ground. Give one copy the other kind of disk work. Let the other carry on as before. Run each copy for 60 more bouts with matching random draws. Repeat in the opposite order. Use 256 independent starts per pair of steering networks. The first pair was used in a pilot. The averages below cover the other seven pairs.

## A change with the same past

When the initial disk was rough, the probability of choosing the rough-trained motor averaged 94.9% at the branch. With a smooth start it averaged 30.0%. The first decision matched between the changed and unchanged copies. The body had yet to experience the new effect.

| Initial disk | Later disk | Mean probability in last ten bouts | Actual choices of rough motor | Individuals favoring it at last decision |
|---|---|---:|---:|---:|
| Rough | Rough | 95.6% | 95.5% | 100% |
| Rough | Smooth | 29.3% | 29.4% | 1.1% |
| Smooth | Smooth | 21.6% | 21.7% | 0% |
| Smooth | Rough | 95.5% | 95.6% | 100% |

Compare rough with smooth later conditions within each shared past, then average the two contrasts per pair. The primary difference in the final ten bouts was **+70.1 percentage points** (95% interval +69.6 to +70.7). Early in the second phase the corresponding difference was +22.6 points. Probability describes a lottery. An individual that favors the smooth motor can still sample the rough one.

## Does changing the preference improve intake?

Two additional copies received the change. One froze its preference after crediting the last meal before the switch. The other lost its private preference, prediction and pending credit at the boundary. All copies retained their physical state. This table gives food totals after the change. Each ten-bout column covers 320 ticks. The full second phase covers 1,920.

| Change | Private memory | First ten | Last ten | All 60 |
|---|---|---:|---:|---:|
| Scraping stops | Continue learning | 6.37 | 7.24 | 39.85 |
| | Freeze | 6.28 | 5.70 | 34.82 |
| | Erase and learn | 7.11 | 7.44 | 43.59 |
| Scraping starts | Continue learning | 21.70 | 28.18 | 161.85 |
| | Freeze | 13.36 | 13.39 | 80.56 |
| | Erase and learn | 23.72 | 28.14 | 164.01 |

Continued learning gained 5.03 units over freezing when scraping stopped and 81.28 when it started. Erasing the old memory yielded another 3.74 and 2.17 units respectively. The experimenter knew exactly when to erase. This is a measure of the cost of carrying the old state across a reversal.

What if the organism had used a much simpler controller from birth? These alternatives start in the same worlds and can arrive at the reversal in different physical states.

| Choice over all 2,560 ticks | Scraping stops | Scraping starts | Mean |
|---|---:|---:|---:|
| Always use the rough-trained motor | 91.26 | 186.87 | 139.06 |
| Learn a preference | 90.16 | 175.77 | 132.96 |
| Fair choice every bout | 74.63 | 117.87 | 96.25 |
| Always use the smooth-trained motor | 64.88 | 64.57 | 64.73 |

Learning gained 36.71 units over chance (+36.37 to +37.07) and lost 6.10 to the better constant (−6.29 to −5.94). Always using the rough motor won for every pair and both orders. Its gains on the working disk were large. When scraping stopped the learner recovered some lost ground, yet its early exploration had already cost it 6.70 units relative to always pushing. The exact ranking depends on the duration and relative payoff of each condition.

## Why was the decline slow?

After seeing the asymmetry we [reconstructed the weight updates](../alife/experiments/bout_updates.py) from recorded intake and choices. This is an exploratory accounting of the actual paths. Changing the rule during a life could change every later experience.

Write `L` for the difference between the two preference weights, or log odds of the rough motor. Let `p` be its probability, `a` one if used and zero otherwise, and `d` the scaled intake minus the predicted value. The change in `L` before clipping is `−.04 L + 1.6 d (a − p)`. Thus a disappointing outcome can favor the rough motor if it followed use of the other motor.

| Change | Bouts completed since switch | Initial L | Decay | Credit after rough motor | Credit after smooth motor | Resulting L | Mean probability |
|---|---:|---:|---:|---:|---:|---:|---:|
| Scraping stops | 2 | 3.381 | −.266 | −.236 | +.237 | 3.116 | 92.4% |
| | 10 | 3.381 | −1.112 | −.406 | +.227 | 2.089 | 84.8% |
| | 34 | 3.381 | −2.053 | −.403 | −.947 | −.023 | 49.3% |
| Scraping starts | 2 | −.867 | +.047 | +1.155 | −.034 | .300 | 55.3% |
| | 10 | −.867 | −.466 | +2.947 | +1.100 | 2.714 | 89.6% |

Each row averages individual log odds and probabilities separately. The two credit terms sum contributions across all lives, divided by the full number of lives. Over the first two bouts after a loss, they almost canceled. After the gain, food collected using the rough motor quickly overturned a much weaker starting preference. Decay alone pushes the weights toward equality. It cannot reverse their order.

The thresholds of two and 34 bouts come from the first crossing of 50% by the **mean probability** on each trajectory. They do not describe a typical individual's switching time. The [reconstructed trajectories](../results/bouts/updates.json) differed from the recorded probabilities by less than .000001 in the seven follow-up pairs.

## Put the preference in a fresh body

After the initial 20 bouts and the credit for the last meal, transfer just the two preference weights to fresh bodies. Freeze them for five bouts. Compare transfers into identical starts with identical subsequent random draws. The old ground, previous movements and value prediction stay behind.

| Where the weights formed | Rough motor probability | Intake with rough disk | Intake with smooth disk |
|---|---:|---:|---:|
| Rough disk | 94.9% | 12.41 | 2.91 |
| Smooth disk | 30.0% | 6.21 | 3.51 |

On a fresh rough disk the rough history added 6.19 units (+6.10 to +6.28). On a smooth one it cost .60 (−.61 to −.59). The preference itself therefore had consequences outside the place where it formed. The individual learned an overall preference. It had no way to represent separate preferences for different contexts.

## Variation across steering pairs

The four probability columns show percentages for the last ten bouts. The primary difference, in percentage points, compares the two possible final surfaces separately within each initial history and averages those differences. The two food columns compare learning with the better fixed motor over the whole life.

| Pair | Rough stays | Rough to smooth | Smooth stays | Smooth to rough | Primary difference | Food when scraping stops | Food when it starts |
|---|---:|---:|---:|---:|---:|---:|---:|
| 176101, pilot pair | 95.48 | 29.04 | 21.26 | 95.52 | +70.36 | −1.19 | −11.45 |
| 176102 | 95.93 | 28.53 | 21.72 | 95.88 | +70.78 | −.96 | −11.21 |
| 176103 | 95.39 | 28.17 | 21.18 | 95.34 | +70.68 | −.21 | −11.54 |
| 176104 | 95.81 | 30.10 | 21.78 | 95.55 | +69.74 | −1.06 | −10.98 |
| 176105 | 95.39 | 29.65 | 21.77 | 95.39 | +69.68 | −1.40 | −11.14 |
| 176106 | 95.61 | 30.29 | 21.60 | 95.42 | +69.57 | −1.47 | −11.67 |
| 176107 | 95.14 | 30.25 | 21.77 | 95.06 | +69.09 | −1.50 | −10.17 |
| 176108 | 95.97 | 28.16 | 21.24 | 96.01 | +71.29 | −1.12 | −10.96 |

We used fresh starts for the pilot pair and kept it separate. Intervals are descriptive pointwise percentiles from 32,768 whole-pair bootstrap draws over the other seven pairs. They reflect variability across these searches in a single environment with a common design.

## Reproduce

[Body and motor adapter](../alife/experiments/bouts.py) · [Segment runner](../alife/learning/segments.py) · [Evaluation](../alife/experiments/evaluate_bouts.py) · [Paired estimates](../results/bouts/summary.json)

Audit all archived histories and regenerate the plot with the [CPU environment](../README.md#reproduce).

```bash
python -m alife.experiments.evaluate_bouts --out results/bouts --audit
python -m alife.experiments.bout_updates --audit
python -m tools.plot_bouts
python -m unittest tests.test_bouts tests.test_evaluate_bouts tests.test_segments tests.test_repertoire
```

We ran the physical trajectories on CUDA. Replace `--audit` in the first command with `--device cuda --capture 4 --reproduce` to compare a new simulation with every stored result. Omit `--out results/bouts` and use `--resume` in place of `--reproduce` for a separate set under `runs/bouts`. CPU and CUDA have different random sequences. During simulation we check the actual choice against its random draw, the length of each bout and the timing of food credit. The audit independently reconstructs preferences from individual choices and meals using double precision. Its largest error across checked probabilities and transferred weights was below .000002.

A second CUDA run after making the selector interchangeable exactly reproduced the stored histories, measurements and estimates across all eight pairs. The extra run checks the implementation. It adds no independent lives to the estimates.

The [transfer test](transfer-choice.md) asks whether a preference rule learned in a stationary filter feeder can work in this moving body.

---

**Related experiment** · [How would you know it’s time to try something new?](departure.md)
