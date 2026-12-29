# Can a body learn whether to repeat its own actions?

[Artificial Life](../README.md) · [Study 83 in the research log](README.md#83--can-an-animal-learn-to-break-a-feeding-habit) · [Glossary of learning](../GLOSSARY.md#learning)

> Imagine four feeding tips reaching four patches of ground. One has just paid off, but it needs time to refill. Here the animal can learn whether repeating the last action tends to help it, separately from remembering which materials hurt.

**Yes, and changing what its motors do can reverse the benefit.** On slowly replenishing ground, a stationary body learned to repeat fewer commands and lived 7.34 steps longer. When the same commands also moved the body, learning cost 4.07 steps. With food moving beneath the stationary body, all three learned weights were positive on average and learning cost 12.61 steps.

[Study design](motor-history-design.md) · [Private motor learner](../alife/neural/motor_history.py) · [Experiment](../alife/experiments/motor_history.py) · [All fits](../results/motor-history/summary.json)

![Three learned weights, the survival differences for each fit and the effects of changing the timing and sign of reinforcement in six body and supply settings.](../results/motor-history/motor-history.png)

## Three numbers that belong to one life

An accurate memory of a harmless material can [lead to starvation](depletion.md) if its food runs out. The shared controller still receives spectra from all its tips, its internal readings and the result of its last contact. We added a record of its last three commands. For each possible action, add a private weight to its score if the action matches the last one, a second if it matches the one before, and a third for three steps back. All three start at zero and can change sign. Waiting is a command too.

A private policy gradient reinforces actions followed by a larger than expected rise in the sum of energy and integrity. It receives neither a cell address nor the amount left to eat there. The gradient uses the action actually taken and the full distribution from which it was drawn. The shared [trained weights](hunger.md) remain fixed.

## Why timing matters

A stationary body had four tips on a periodic square, with 25% of missing food restored per decision. We followed every starting body for up to 192 decisions. The first 48 and full counts both record decisions survived. Death on the first decision counts as zero.

| Private update | First 48 | Full 192 | Intake | Damage | Starved | Survived |
|---|---:|---:|---:|---:|---:|---:|
| Frozen at zero | 25.90 | 72.81 | 151.64 | 19.23 | 47.27% | 29.53% |
| Learn from preceding command | 26.70 | 80.15 | 180.33 | 22.01 | 39.94% | 34.38% |
| Credit one decision too far back | 18.64 | 22.65 | 42.85 | 8.18 | 77.07% | 1.68% |
| Reverse the change in reserves | 15.73 | 16.57 | 29.78 | 8.02 | 77.15% | 0.16% |

The ordinary update gained .79 steps in the first 48 (95% interval −.10 to 1.45). Over the full trial it gained **7.34** (2.86 to 10.99), beat the late update by 57.50 and beat the reversed update by 63.57. The five follow-up gains over frozen were −1.17, 12.44, 9.70, 10.17 and 5.54. The three earlier development fits gained 14.40, 9.40 and 10.93.

Mean consecutive command repeats fell from 33.88 to 11.05 per starting body. Consecutive positive meals from the same cell fell from 29.11 to 6.07 even though the learner lived longer. Less repetition was associated with more food and also somewhat more injury.

## One update in six different settings

The first weight is the contribution of an immediate repeat to its action score. Average it over live decisions within each fit. Consecutive meals count repeated cells per starting individual. The last column compares time alive with learning against frozen weights in the same setting.

| Body and supply | First weight | Consecutive meals, frozen → learning | Steps with learning | Difference and 95% interval |
|---|---:|---:|---:|---:|
| Anchored, 25% | −3.47 | 29.11 → 6.07 | 80.15 | +7.34 [2.86, 10.99] |
| Moving, 25% | −1.11 | .84 → .72 | 120.69 | −4.07 [−6.81, −1.33] |
| Anchored, 50% | −.04 | 88.19 → 81.70 | 131.46 | −9.40 [−15.67, −3.05] |
| Food moves, 25% | +.64 | 88.32 → 93.19 | 129.10 | −12.61 [−21.81, −3.41] |
| Anchored in 3D, 25% | −3.44 | 34.47 → 5.04 | 107.34 | +1.53 [−8.14, 10.71] |
| Moving in 3D, 25% | −1.47 | 2.60 → 2.48 | 120.44 | −10.59 [−18.21, −2.97] |

With movement, a command can reach fresh food even if the body just repeated it. All five follow-up fits lost time with either moving body. The seven-tip body in a periodic cube used the same private update without adjustment. The anchored version reduced repeated meals, but the survival difference varied in sign. Changing the number and arrangement of receptors and the shape and size of the habitat together prevents attributing this difference to dimensionality alone.

A short-term increase in reserves need not predict survival. For instance, a full reserve hides gains and waiting can restore integrity. Neither limit requires a bug in the gradient. The [population study](brood.md) asks what happens when newborns can inherit a tendency to learn while starting with empty command histories.

## Reproduce

Each fit used four batches of 256 new worlds per setting with matched starts and draws. Intervals are pointwise estimates from 32,768 paired resamples of the five follow-up fits. The small set of trained controllers limits precision.

```bash
python -m alife.experiments.motor_history --out results/motor-history --audit
python -m tools.plot_motor_history
```

The CPU audit replays physical outcomes from stored choices and checks recorded weight totals. Replace `--audit` with `--reproduce` to regenerate the command sequences and private weights.

---

**Related experiment** · [Can selection switch on learning?](brood.md)
