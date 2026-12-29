# An internal signal learned when to let go of an old movement

[Artificial Life](../README.md) · [Study 28 in the research log](README.md#28--can-an-internal-signal-regulate-when-a-body-should-forget) · [Glossary of brains and memory](../GLOSSARY.md#brains-and-memory)

> Forgetting an old way of moving can help just after the controls change and cost food the rest of the time. A small neural network in the animal controls signals that can make old movement lessons fade faster or slower.

Each body learns how to drive its own motor from scratch. A second neural system observes its experience and can change one thing, the fraction of the movement and value weights retained at each update. It cannot turn the body or tell it which action was good. We trained that regulator in short lives and froze it for longer tests.

After a hidden motor reversal, the version with two decaying concentrations briefly lowered mean retention from 99.79% to **82.68% per step**. The timing mattered. On a mixture of stable and reversed motors, it gained **58.7% more net energy** than the best constant retention in an eleven-point search. A recurrent network without the separate decay equations did a little better still.

[Inspect two lives](https://26medias.github.io/artificial-life/inspect.html?record=motor-regulated.json) · [Training design](consolidation-design.md) · [All 24 controllers](../results/consolidation/policies/) · [All trials](../results/consolidation/evaluation/)

![Retention falls after the first bad experiences, and delaying that change postpones recovery. Every learned policy lies above the fixed tradeoff curve.](../results/consolidation/regulation.png)

## Three different things change

1. **The body** starts with one of eight possible motor mountings. It takes up stock as it moves and pays for movement and maintenance. Its only external measurements for this experiment are the stock at the center and eight tips.
2. **The private learner** starts with zero action weights, value weights and traces. Changes in reserve drive its actor and critic. Everything this learner acquires belongs to that individual.
3. **The shared regulator** was trained across many lives. It compresses nine readings, a recent reserve change and the previous prediction to six numbers. A decoder trained on the same frames tries to reconstruct the inputs. Three recent embeddings and two previous internal values drive two outputs. A bounded readout controls how much of the private weights carries forward.

In the **leaky** model, the outputs change two private concentrations with different rates of accumulation and decay. The concentrations inhibit each other's uptake. **Direct** replaces both concentrations with current outputs. It retains recurrent feedback and the same number of parameters, 985 including the training aids. **Fitted** starts with the leaky equations and can also learn four decay and uptake parameters. The physiological equations and connection to retention are designed. None of the channels is given an emotion label.

The [training program](../alife/experiments/consolidation.py) fits the shared weights from the energy returns of actions chosen during private learning. It differentiates the sampled actions' log probabilities through prior weight updates. Physical movement and sensory observations are outside this gradient. Training lives last 256 ticks. They include stable motors and single or repeated half-turns. We kept the last of 320 updates for every fit. Eight independent seeds per model gave 24 fits in total. See [the protocol](consolidation-design.md) for the training distribution, fixed parameters and excluded pilot.

## What does the regulator buy?

Test 2,048 new physical worlds with matched draws for each fit. The ordinary change occurs at decision 320 in a 640-step life. Stable and reversed test worlds receive equal weight in the main comparison. All values in the table are **net energy per tick × 1,000** over decisions 320–639, except the repeated-change column, which measures the entire life.

| Retention | Equal mix | Stable | Reversed | Quarter-turn | Repeated | Slower and reversed |
|---|---:|---:|---:|---:|---:|---:|
| Fixed .99 | 12.94 | 18.82 | 7.06 | 14.26 | 5.27 | −9.35 |
| Best fixed for each column | 12.94 | **26.35** | 8.23 | 14.78 | 5.27 | −6.38 |
| Leaky | 20.54 | 24.38 | 16.71 | 17.27 | 10.55 | −4.15 |
| Direct | **21.13** | 25.08 | **17.17** | **17.63** | **10.93** | **−1.93** |
| Fitted | 20.61 | 24.33 | 16.89 | 17.38 | 10.65 | −3.71 |

The best constants in column order were .99, 1, .985, .994, .99 and .98. Each was selected in hindsight on the same test worlds, using one value across all individuals. The table does not combine the best stable and best reversed policies into one competitor.

All eight leaky fits beat the best constant on the mixture. The mean difference was **+7.60 [7.33, 7.88]**. Against direct it was −.58 [−1.06, −.07] and against fitted it was −.07 [−.30, +.13]. Each interval is a descriptive 95% percentile interval from 32,768 paired resamples of eight training indices conditional on these test worlds. Thousands of test lives do not create thousands of independent trained regulators.

The quarter-turn was absent from training. The leaky controller still gained 2.49 more than the best constant. The slower body exposed a limit. With speed reduced from .13 to .075 and all other physical settings left alone, every model lost energy on average over the 320 ticks following reversal. The leaky model was gaining 4.34 per tick in the scaled units over the last 80 ticks, but had lost 15.41 per tick over the first 80. This transfer changed both the distance traveled per command and how often it could reach fresh stock.

## Replay the exact retention values

The leaky twins were identical through the retention decision at tick 320. The first affected movement could change the signal one decision later. Mean retention reached its minimum at tick 330 and was back to 95.67% at tick 352. Over decisions 321–352, the mean was 90.15% on the reversed branch and 99.78% on the stable branch.

We reran the physical simulation with the private learner still receiving the true energy changes. Only the retention readout was replaced. Replaying a body's own schedule recreated its decisions and final state exactly.

| Intervention on the reversed body | Net × 1,000 | Benefit of intact timing, paired interval |
|---|---:|---:|
| Own regulator | 16.71 | — |
| Stable twin's schedule | −15.94 | +32.65 [29.64, 35.56] |
| Own post-change values delayed by 80 ticks, wrapping around | 4.87 | +11.83 [11.65, 12.01] |
| Stable twin during the first 32 affected updates only | 12.73 | +3.98 [3.92, 4.03] |

The circular shift preserves the set of retention values, including every large decrease. Replaying the reversed twin in a stable world cost 4.93. With repeated changes, assigning each body the schedule of the next world cost 6.16 over the whole life. These comparisons identify the effect of timing, including all subsequent changes in movement and experience. They cannot establish the meaning of an individual concentration.

## What measurements affected regulation?

We zeroed a set of inputs to the leaky regulator throughout life. The action and value learner continued to receive the original field and energy readings.

| Input suppressed in the regulator | Stable net × 1,000 | Reversed net × 1,000 |
|---|---:|---:|
| None | 24.38 | 16.71 |
| Stock array | 25.50 | 15.76 |
| Reserve change | 18.74 | 0.12 |
| Previous prediction | 26.12 | 15.32 |
| All | 26.13 | −24.22 |

Removing the reserve change hurt recovery most among single blocks. With all inputs suppressed, the policy kept a nearly permanent movement habit. Stable lives benefited. These blocks can present unfamiliar combinations to the encoder, so the measured effects depend on the chosen intervention.

## Reproduce and audit

```bash
python -m unittest tests.test_regulated_motor
python -m alife.experiments.consolidation --device cuda --graph --resume
python -m alife.experiments.evaluate_consolidation --device cuda --resume
python -m alife.experiments.evaluate_consolidation --audit \
  --root results/consolidation/policies --out results/consolidation/evaluation
MPLBACKEND=Agg python -m tools.plot_consolidation
python -m examples.record_motor --regulated
```

The published runs use CUDA. Omit `--device cuda --graph` for CPU training and `--device cuda` for CPU tests. Separate devices can produce different trajectories. The [accelerated course](../alife/experiments/motor_course.py) removes contact and life cycle work that cannot affect these solitary, funded lives. [Tests](../tests/test_regulated_motor.py) compare it step by step with the general engine on both devices. The [audit](../alife/experiments/evaluate_consolidation.py) loads the fitted parameters, checks intervention timing and paired prefixes, compares time and world averages and regenerates the [estimates](../results/consolidation/evaluation/summary.json).

A [population test](gate-selection.md) asks whether the regulator also helps when food is shared, lives can end early and parents pay to reproduce.

---

**Related experiment** · [When should an animal let go of a memory?](revision.md)
