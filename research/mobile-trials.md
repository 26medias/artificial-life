# Does inherited sampling help in a new body?

[Artificial Life](../README.md) · [Study 73 in the research log](README.md#73--could-a-stationary-feeder-teach-a-moving-animal-to-explore) · [Glossary of worlds and bodies](../GLOSSARY.md#worlds-and-bodies)

> A circuit evolved in animals that never moved and chose between two feeding filters. We put it in charge of choosing how to steer. Can a tendency to give an old option another try survive a change of body and task?

**A 33-parameter circuit evolved in stationary bodies helped a moving body take advantage of a change.** Descendants from environments where a poor option could improve earned 87.54 units of food after a new opportunity appeared. Descendants selected with constant opportunities earned 68.18. The difference was positive in 62 of 64 population pairs.

The same circuit was sensitive to the units of its internal sensor. Doubling the reading for each meal reduced 87.54 to 37.23, without changing what any given meal provided.

[Design](mobile-trials-design.md) · [Newborn circuits](../results/prospecting/cohorts/) · [Mobile tests](../results/mobile-trials/) · [Paired estimates](../results/mobile-trials/summary.json) · [Implementation](../alife/experiments/mobile_trials.py)

![The use of a motor after scraping becomes productive, the intake it yields compared with six alternatives, and the loss of the advantage when a meal reading doubles](../results/mobile-trials/mobile-trials.png)

## What moved between bodies?

In the [original experiment](prospecting.md) a stationary body could open one of two filters. In the rise populations a poor filter sometimes became rich during a life. In the fixed populations its yield never changed within a life. Both histories gave the same expected number of rich decisions. Selection operated through food intake over 2,000 generations.

We put every newborn's inherited circuit into a body with a panorama, local ground sensors and [two steering networks](abrasion.md). One network had been selected where pushing a loose disk exposed food, the other where it had no such effect. We call these the rough and smooth motors. A motor controls steering over the next 32 movements, responding to the scene at every step. The circuit chooses the motor. Its only inputs are a record of which motor it just used and the preceding meal, measured as mean intake per movement divided by .03.

No private state, motor skill or sensory map came from the filter body. The inherited circuit started with zero activity. Neither the circuit nor the motors underwent further fitting. Every 256-member population used all eight motor pairs, with 32 bodies per pair tested alone.

## Scraping starts to work

For 32 decisions the disk moved when pushed and exposed no food. At the next decision scraping began to expose food. An identical branch kept the disk smooth. We retained earlier activity, the disk position and depleted ground. Each lineage could arrive at the same change in a different physical state.

| Choice rule | Rough before | Tried rough | Rough after | Disk travel | Food after |
|---|---:|---:|---:|---:|---:|
| Rise | 41.0% | 96.9% | 96.1% | 39.09 | 87.54 |
| Fixed | 33.7% | 67.0% | 68.0% | 32.74 | 68.18 |
| Fall | 28.1% | 57.5% | 60.5% | 30.39 | 63.02 |
| Drift | 50.4% | 92.9% | 47.6% | 31.94 | 54.77 |
| Original founders | 50.1% | 97.6% | 48.8% | 32.02 | 55.27 |
| Rise with a constant reading | 49.9% | 95.4% | 50.1% | 32.27 | 56.13 |
| Random | 49.9% | 99.96% | 49.9% | 32.16 | 55.72 |
| Meal average per motor | 17.7% | 85.8% | 98.6% | 33.87 | 81.66 |
| Always rough | 100% | 100% | 100% | 52.56 | 93.33 |
| Always smooth | 0% | 0% | 0% | 13.17 | 26.03 |

The before and after columns use the last eight choices of each half. A trial means at least one use in the first twelve choices after the change, including prior users. Disk travel covers the whole life. Food covers the final 32 choices. The average rule moved each selected motor's estimate halfway toward its latest meal. It started both estimates at one. The fixed history refers to the filter environment during evolution. Its descendants could still switch motors.

The **primary difference was +19.36 food units** [16.81, 21.88] for rise over fixed. Subtracting each lineage's result on ground that stayed smooth gave +20.32 [17.59, 23.00]. The disk traveled 6.35 units farther [5.40, 7.30]. The four blocks of 16 matched populations gave food differences of +14.27, +24.08, +15.65 and +23.44.

The original founders tried the motor about as often as the rise descendants. When we gave the rise descendants a constant reading of one after every decision, they also tried it frequently. Their food fell by 31.41 [30.61, 32.19]. Using feedback after sampling mattered. The body could affect the scene with either motor, so a motor trial need not be its first chance to detect the change.

## When does this pay?

Each cell shows food in the last 32 choices followed by lifetime food. Start and stop change the disk after choice 32. Smooth and rough keep its effect unchanged for all 64 choices.

| Source | Start | Smooth | Stop | Rough |
|---|---:|---:|---:|---:|
| Rise | 87.54 / 109.59 | 22.14 / 44.19 | 21.98 / 108.18 | 91.59 / 177.78 |
| Fixed | 68.18 / 90.63 | 23.09 / 45.54 | 20.50 / 106.25 | 89.80 / 175.55 |
| Fall | 63.02 / 85.94 | 23.66 / 46.58 | 22.43 / 106.48 | 87.10 / 171.15 |
| Drift | 54.77 / 76.18 | 21.46 / 42.88 | 21.94 / 76.47 | 55.18 / 109.71 |
| Founders | 55.27 / 76.71 | 21.48 / 42.92 | 21.78 / 76.29 | 55.27 / 109.79 |
| Meal average | 81.66 / 105.31 | 24.42 / 48.07 | 23.68 / 114.34 | 93.89 / 184.55 |
| Always rough | 93.33 / 111.33 | 17.94 / 35.94 | 18.55 / 110.78 | 93.90 / 186.12 |
| Always smooth | 26.03 / 51.96 | 26.27 / 52.19 | 25.96 / 51.58 | 25.71 / 51.34 |

When scraping started to pay, the rise circuit gained 5.89 units [5.27, 6.48] over the running average in the second half but lost 5.79 [5.23, 6.37] to always using the rough motor. It lost 1.74 [1.22, 2.28] to that motor over the full life. The best single motor is chosen in hindsight for each pair and test. It cannot anticipate the next environment.

Where scraping stayed ineffective, rise descendants lost 1.36 [0.93, 1.78] over the full life relative to fixed descendants. When scraping stopped paying, 93.6% of rise and 42.5% of fixed descendants tried the smooth motor within twelve decisions. In the last eight choices they still used the rough motor 43.1% and 64.8% of the time.

## A change of units

We multiplied the internal meal reading throughout each life while keeping physical intake and available actions unchanged. Later meals can change as a consequence of different actions. Below are paired second-half food differences for start, in motor seed order 176101 through 176108.

| Reading | Rise | Fixed | Difference and 95% interval | Difference for each motor pair |
|---|---:|---:|---:|---|
| Half | 83.16 | 80.52 | +2.64 [0.54, 4.88] | +2.86, +2.41, +2.71, +3.33, +2.50, +2.60, +2.16, +2.55 |
| Original | 87.54 | 68.18 | +19.36 [16.81, 21.88] | +19.75, +18.89, +19.95, +19.24, +18.39, +19.85, +19.31, +19.52 |
| Double | 37.23 | 39.61 | −2.38 [−5.07, 0.38] | −3.50, −2.35, −1.37, −2.66, −3.04, −1.65, −2.00, −2.50 |

With double readings, only 42.4% of rise descendants tried the rough motor within twelve choices and its use fell to 15.8% in the last eight. All eight motor pairs gave a negative mean difference, yet the interval over populations includes zero. These eight means reuse the same populations.

The circuit transferred between a stationary body and a moving one through a shared record of action and intake. Its response depended on the measurement scale supplied by the experimenter. A [further test](relative-intake.md) gives the body a private reference for what counts as a large meal.

## Check the result

All 14 conditions used 64 populations of 256 starts on each of four tests. Intervals are descriptive, pointwise and conditional on these eight steering pairs. We used 32,768 matched resamples of populations with seed 182201. The four blocks used separate evolution and test streams. Constant readings, alternative scales and all other controls are in the [archive](../results/mobile-trials/). The audit checks the originating weights, timing, branch agreement and motor-specific totals, then rebuilds every comparison.

```bash
python -m alife.experiments.mobile_trials --out results/mobile-trials --audit
python -m tools.plot_mobile_trials
```

For new trials from the published circuits and steering networks, run the following from the repository root. Leave out `--device cuda --capture 16` for CPU. To compare a full GPU replay with the published measurements, replace `--out runs/mobile-trials` with `--out results/mobile-trials --reproduce`.

```bash
python -m alife.experiments.mobile_trials --device cuda --capture 16 --out runs/mobile-trials
```

---

**Related experiment** · [Can an animal tell how big a meal really is?](relative-intake.md)
