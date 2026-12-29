# Can a hungry body learn to risk a familiar injury?

[Artificial Life](../README.md) · [Study 78 in the research log](README.md#78--would-you-eat-something-dangerous-to-avoid-starving) · [Glossary of brains and memory](../GLOSSARY.md#brains-and-memory)

> Every meal in this current restores energy. Some also use up part of the animal’s health. A single dangerous meal might save a starving animal or kill a wounded one. The brain has to decide when to open an inlet.

**Sensing two competing needs improved survival in all eight matched training runs.** The controller with persistent internal signals lived 23.09 of 48 steps. Its counterpart trained without reserve readings lived 19.95. The paired gain was 3.15 steps, with a 95% interval of 1.39 to 5.42. Removing passive retention and inhibition gave the longest survival, 32.02 steps. Even that controller usually refused a familiar injury when we suddenly set its energy reading low.

[Experiment design](hunger-design.md) · [Training](../alife/experiments/hunger.py) · [Tests](../alife/experiments/evaluate_hunger.py) · [Measurements](../results/hunger/evaluation/summary.json)

![Survival for four trained regulators, time lost under three sensory interventions and individual responses to a conflict between hunger and injury.](../results/hunger/hunger.png)

## One action changes both needs

A body in a current can open either inlet or wait. A meal restores five energy. Some meals also cost five integrity. Every step consumes two energy and repairs one integrity. Death follows when either store reaches zero. Material signatures and effects are drawn anew for each life. Six noisy channels at each inlet tell the body what is passing. Only an actual meal reveals its effect.

The actor was trained to earn one unit for each step survived. A shared encoder also learned to reconstruct the local readings. During a life, a four-entry private memory associates signatures with experienced effects. A neural regulator uses the last three frames and its two previous concentrations. Only the regulator receives the internal measurements. The motor uses the current embedding, recall and updated concentrations. At evaluation the weights are fixed. Each body starts with an empty memory.

| Treatment | Steps alive | Survived all 48 | Meals | Injuries | Died hungry | Died of injury |
|---|---:|---:|---:|---:|---:|---:|
| Unfelt | 19.95 | 20.6% | 15.67 | 2.89 | 24.7% | 54.7% |
| Latent | 23.09 | 29.5% | 16.87 | 3.02 | 18.8% | 51.7% |
| Grounded | 23.88 | 30.0% | 16.44 | 3.30 | 19.5% | 50.5% |
| Immediate | 32.02 | 50.7% | 19.45 | 4.18 | 10.4% | 38.9% |

All quantities include every starting body. The immediate controller had more injuries over its longer lifetime and fewer deaths from either cause. The primary latent minus unfelt differences were +.28, +2.29, +.82, +9.90, +2.95, +.71, +3.05 and +5.17 steps.

**Unfelt** receives two constants throughout training and testing. **Latent** gets the true fractional stores. **Grounded** also trains the concentrations to predict the corresponding deficits. That reduced mean squared errors from .347 and .210 to .094 and .101. The gain in life relative to latent was .79 steps (−2.09 to +3.59). **Immediate** uses the true measurements without the deficit targets and replaces the two concentrations on every decision. It retains neural recurrence. It outlived latent by 8.93 steps (6.40 to 11.10). The comparison changes retention, uptake and inhibition together.

## How did each policy use information?

These are steps alive when we intervened throughout evaluation. For a donor we played the readings of another body on its original trajectory, retaining its final levels after death. The recipient still paid its own costs.

| Treatment | Ordinary | Fixed readings | Recall blocked | Both changes | Donor readings |
|---|---:|---:|---:|---:|---:|
| Unfelt | 19.95 | 19.95 | 10.21 | 10.21 | 19.95 |
| Latent | 23.09 | 21.38 | 13.79 | 11.15 | 20.13 |
| Grounded | 23.88 | 19.58 | 15.06 | 10.72 | 16.75 |
| Immediate | 32.02 | 19.33 | 27.41 | 15.37 | 11.71 |

Fixing both readings at half capacity cost the immediate controller 12.70 steps (10.92 to 14.34). Blocking recall cost 4.61 (4.13 to 5.12). Borrowed readings cost 20.32 (19.25 to 21.35). They can conflict with the recipient's own experience.

We also changed the current without training again. The last column replaces both surfaces each step, preventing true repeat encounters. The reference policies either sample the first inlet every time or draw uniformly over all actions including waiting.

| Treatment | Two inlets | One | Four | Two always new |
|---|---:|---:|---:|---:|
| First | 8.21 | 9.28 | 7.90 | 6.50 |
| Random | 10.81 | 10.37 | 9.56 | 9.77 |
| Unfelt | 19.95 | 16.18 | 18.00 | 9.89 |
| Latent | 23.09 | 17.29 | 21.19 | 13.02 |
| Grounded | 23.88 | 18.28 | 22.24 | 15.74 |
| Immediate | 32.02 | 26.64 | 32.46 | 28.81 |

## A sudden warning of starvation

We imposed a harmful meal and two waits. With one familiar site and identical preceding observations, we changed the final readings from frail (eight energy, two integrity) to hungry (two energy, eight integrity). Taking the meal kills the frail body. Waiting kills the hungry one. These are probabilities on a controlled decision.

| Treatment | Eat when frail | Eat when hungry | Difference in percentage points |
|---|---:|---:|---:|
| Unfelt | 3.821% | 3.821% | 0 |
| Latent | .125% | .136% | +.010 |
| Grounded | .151% | .577% | +.425 |
| Immediate | .007% | 5.156% | +5.149 |

The immediate contrast varied from .006 to 20.28 points across fits. Changing energy alone increased acceptance by 2.98 points averaged across integrity levels. Lowering integrity alone reduced it by 2.17 points averaged across energy levels. The same hungry controller accepted a familiar harmless surface 99.999% of the time. After the injury it accepted a **new** mark 50.67% of the time when hungry and .24% when frail.

Exchanging both concentrations reproduced the donor probability exactly, as required by the wiring. Averaging each single-channel exchange over both settings of the other channel attributed 3.99 and 1.16 points of the familiar contrast to the two concentrations. Their meanings can vary by fit.

A sudden reading of two integrity after the imposed waits falls outside the histories available to survivors. This test identifies a response to a signal. The [follow-up](need.md) changes the history and counts real decisions where eating or waiting was lethal. Neither measurement establishes a subjective emotion.

## Reproduce

There are 4,096 common test lives per setting and fit and 1,024 matched probe cases. Pointwise intervals use 32,768 paired resamples of the eight training seeds, conditional on these test cases. The archives include all final weights, training records, batch balances, probes and source fingerprints.

```bash
python -m alife.experiments.hunger --out results/hunger/policies --audit
python -m alife.experiments.evaluate_hunger --out results/hunger/evaluation --audit
python -m tools.plot_hunger
```

The audit runs on CPU. To repeat training replace the first `--audit` with `--device cuda --graph --reproduce`. For evaluation replace the second with `--device cuda --reproduce`. For new runs omit the archive flags, use fresh output directories and give the evaluation command `--root` pointing to the new policy directory.

---

**Related experiment** · [Can equally successful brains disagree about taking risks?](need.md)
