# Can a body learn when to leave a familiar route?

[Artificial Life](../README.md) · [Study 98 in the research log](README.md#98--can-an-animal-learn-when-to-leave-a-familiar-route) · [Glossary of learning](../GLOSSARY.md#learning)

> An animal following a familiar route can choose to take a random step instead. When is exploring worth the detour? We can swap schedules among animals while keeping the same total amount of exploration in the population.

**Timing helped. A fixed exploration rate was still competitive.** On a plane with distinct textures, the lower of two nutrient stores averaged **59.25%** of capacity when the learner chose when to try a random movement. Giving each individual another's schedule reduced that to **54.89%**. A fixed one-in-four chance of choosing at random gave **60.51%**.

[Design](exploration-design.md) · [Regulator and motor](../alife/neural/exploration.py) · [Fitted networks](../results/exploration/policies/) · [Individual histories and estimates](../results/exploration/evaluation/)

![A timing advantage on the distinct plane, with little difference from the best fixed rate there. Repeated textures favor leaving the planner alone.](../results/exploration/exploration.png)

## Same amount of exploration, different timing

In an [earlier experiment](sustenance.md), many individuals found one nutrient and kept returning to it until the end of the trial. A body with two stores can run out of one while the other is full. Can its own experience help it decide when to ignore an apparently good route?

Each movement consumes 1/16 of both stores. Entering a nutrient site refills the corresponding store. A [planner](routes.md) chooses among the commands with the highest predicted value using only the routes that individual has experienced. A trained neural regulator controls the probability of drawing from all commands instead. A random draw can still select the planner's favorite. We count both the decision to draw at random and any actual departure from the maximizing set.

For each of 96 individuals in a batch, record the 768 decisions to use one distribution or the other. Run each life again with **the entire schedule from the preceding individual**, wrapping around at the end. The number of random choices at each step stays exactly the same across the population. The same sequences of long runs and short bursts occur. Each individual still sees its own world and builds its own map. This breaks the connection between a schedule and the circumstances that produced it.

A check using the original schedule reproduced every action and set of maximizing commands. Reassigning schedules changed the paths. The main contrast includes everything that happened after choices diverged.

| Distinct plane | Lower store | Both supplied | Found both | Random draw in final 96 moves | Departed in final 96 |
|---|---:|---:|---:|---:|---:|
| Own timing | 59.25% | 81.67% | 87.88% | 9.63% | 6.39% |
| Reassigned | 54.89% | 75.13% | 82.48% | 9.63% | 6.41% |
| Hide levels from regulator | 57.11% | 79.54% | 86.93% | 11.91% | 7.95% |
| Planner every step | 30.56% | 40.44% | 48.96% | 0% | 0% |
| One in four | 60.51% | 89.26% | 94.98% | 25.14% | 16.71% |
| Uniform every step | 6.77% | 16.47% | 100% | 100% | 57.58% |

The first two columns average over moves 385–768. Both supplied means that both stores were above zero. Found both means that the body visited both nutrients at least once by move 768. Empty stores never stopped movement. The uniform motor illustrates why discovery alone can give a misleading impression of success.

## What the regulator could use

A three-frame neural regulator with four concentrations receives a local sensory code, the two store levels, recent intake, the best predicted action value and the fraction of commands with a record here. The planner scores the same actions whether or not the regulator can read the stores directly. When we fixed both inputs to half capacity at the regulator alone, the mean lower store fell by **2.13 points** [1.04, 3.16]. Intake and predicted value still carried information about need.

On the distinct plane the learner drew at random on **11.61%** of decisions before finding either nutrient, **12.75%** after finding one and **7.80%** after finding both. We classified decisions from past visits and averaged each conditional rate over fits. The network had no visit count. Time, experience, reserves and memory coverage also differed between these groups. The overall draw rate was 8.78% in the first 96 moves and 9.63% in the last 96. A general decline with age would be a poor description of this result.

We supplied the planner, the two distributions and how lower reserves affect the training return. An encoder learned to reconstruct noisy mixtures. The regulator learned offline from the amount in the lower store on distinct planes. Its weights stayed fixed during evaluation. Each individual formed its own sensory records and links and had private regulatory state. These observations do not establish curiosity or a deliberate search for information.

## Change the body and the surroundings

Keep the trained weights. Compare four movements on a plane, six in a volume and three at each site of a directed network. Draw an independent texture at each site or reuse a set of twelve or four. Every entry below is the lower store as a percentage of capacity in the second half of life. Differences are in percentage points with pointwise 95% intervals.

| Setting | Own | Reassigned | Own minus reassigned | Own minus best fixed |
|---|---:|---:|---:|---:|
| Plane, distinct | 59.25 | 54.89 | +4.36 [2.21, 6.76] | −2.18 [−6.07, 1.08] |
| Volume, distinct | 64.41 | 57.83 | +6.58 [4.08, 8.88] | −1.30 [−3.87, 1.38] |
| Network, distinct | 58.38 | 56.65 | +1.74 [.35, 3.14] | −.84 [−2.52, .79] |
| All bodies, distinct | 60.68 | 56.46 | +4.23 [2.47, 6.09] | −1.00 [−3.40, 1.17] |
| All bodies, twelve | 22.55 | 21.13 | +1.42 [.65, 2.11] | −11.07 [−12.36, −9.62] |
| All bodies, four | 10.05 | 9.66 | +.38 [.09, .72] | −9.80 [−10.66, −8.88] |
| All nine settings | 31.09 | 29.09 | +2.01 [1.38, 2.72] | +.32 [−.16, .79] |

**Best fixed** picks the strongest of seven rates for each fit using its test results. That comparison has the benefit of hindsight. Within a pooled row one fixed rate must serve all the settings in that row. Averaging before choosing can change which rate wins. The individual fixed rates give a simpler comparison.

| Setting | Never | 1/32 | 1/16 | 1/8 | 1/4 | 1/2 | Always |
|---|---:|---:|---:|---:|---:|---:|---:|
| Plane, distinct | 30.56 | 46.93 | 57.03 | 60.36 | 60.51 | 48.03 | 6.77 |
| Volume, distinct | 39.06 | 53.27 | 60.03 | 63.67 | 65.68 | 53.14 | 6.93 |
| Network, distinct | 34.50 | 51.02 | 55.74 | 58.81 | 57.62 | 45.39 | 10.19 |
| All bodies, distinct | 34.71 | 50.41 | 57.60 | 60.95 | 61.27 | 48.85 | 7.96 |
| All bodies, twelve | 33.62 | 25.39 | 23.36 | 20.90 | 18.74 | 14.93 | 7.96 |
| All bodies, four | 19.85 | 11.64 | 10.27 | 9.58 | 9.18 | 8.85 | 7.96 |
| All nine settings | 29.39 | 29.14 | 30.41 | 30.48 | 29.73 | 24.21 | 7.96 |

With four textures, using the planner every step held almost twice as much in the lower store as the learner did. That planner already often changes course when the same sensory record represents different places. Breaking out of a familiar route has different consequences when the body cannot reliably return.

## Reproduction

We kept [development fit 217101](exploration-design.md#development-result-and-fixed-follow-up) separate. Each of eleven further fits used a different encoder, training history and new worlds. Give all 96 starting worlds in each setting equal weight, then average the relevant settings within each fit. Resample complete fits 32,768 times. The primary difference was positive in all eleven. The individual effects in points for 217102 through 217112 are

```text
3.18  1.07  6.97  2.11  8.86  13.00  3.92  6.97  0.02  0.68  1.16
```

The remaining comparisons are exploratory. The audit checks every motor against the recorded maximizing sets, reconstructs the bodily histories and confirms the reassignment and ordering of the fixed schedules. Only the diagnostic rate is rounded to 1/255 after the choice. The [stored binary draw](../alife/analysis/exploration.py) preserves the actual decision.

Use the [repository environment](../README.md#reproduce) with the [encoders](../results/routes/) and the archives above.

```bash
python -m unittest tests.test_exploration
python -m alife.experiments.exploration --out results/exploration/policies --audit
python -m alife.experiments.evaluate_exploration --out results/exploration/evaluation --audit
python -m tools.plot_exploration
```

For exact regeneration on the original CUDA setup use `--device cuda --graph --reproduce` instead of the first `--audit` and `--device cuda --capture 4 --reproduce` instead of the second.

---

**Related experiment** · [Can an animal find food again when it can land anywhere?](wayfinding.md)
