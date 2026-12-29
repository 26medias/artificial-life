# Does a body need a history of hunger to risk an injury?

[Artificial Life](../README.md) · [Study 79 in the research log](README.md#79--can-equally-successful-brains-disagree-about-taking-risks) · [Glossary of experiments](../GLOSSARY.md#experiments)

> To test whether a creature will risk an injury, we can set its energy near zero for one decision. We can also let it experience the whole decline. The two tests give the brain different evidence about how urgent the situation is.

**Five of seven trained controllers usually accepted a previously harmful meal when refusing it meant death. Two almost always refused.** The difference appeared both in a controlled test and in lives where the bodies made every choice. All seven lived between 31.69 and 34.30 steps on average. A single survival score hides the difference.

[Design](need-design.md) · [Paired histories](../alife/experiments/need.py) · [Survival accounting](../alife/analysis/meals.py) · [Data](../results/need/summary.json)

![Hunger effects for each controller when we changed a single reading or its entire history, choices under free behavior and steps lost relative to perfect foresight.](../results/need/need.png)

## When a single reading is misleading

The [first hunger experiment](hunger.md) gave a controller the last reading of a starving body while leaving it the preceding experiences of a well-fed one. Here we let real changes in energy and integrity produce four consecutive readings. We used the same frozen controllers. The primary comparison uses the immediate treatment, chosen after seeing one training seed. Its regulator can use earlier sensory frames and earlier concentrations even though it has no passive retention.

Each body took one harmful meal, waited twice and faced the same surface. We imposed the first three actions. We verified that the two bodies had identical records of the material and no remaining signal for the last contact. The hungry body reached two energy and eight integrity. The frail one reached eight energy and four integrity. Only eating would save the first. Only waiting would save the second.

We computed the probability of eating when hungry minus that when frail. In the two partial interventions, the other part of each history came from a third body reaching eight units of both stores. All controllers saw the same 1,024 marks and noise samples.

| Treatment | Change only the last reading | Change only the earlier readings | Change both together |
|---|---:|---:|---:|
| Unfelt | 0 | 0 | 0 |
| Latent | +.01 | +.17 | +.22 |
| Grounded | +.11 | +2.29 | +5.28 |
| Immediate | +12.47 | +15.49 | +66.06 |

Values are percentage points. For the immediate controller, the full effect exceeded the last-reading effect by **53.59 points** (95% interval 25.42 to 80.70). The change was positive in every follow-up fit. The separate changes do not add up to the combined one. Changing the last reading in isolation misses how a body uses that reading in context.

At the same decision, the immediate controller accepted the harmful surface with probability 66.06% when hungry and .006% when frail. It accepted a familiar harmless surface with probabilities 100% and 92.70%. A new mark after a harmful meal gave 99.35% and .20%. When both reserves were low neither action could avert death. The probability of taking the harmful meal was 42.96%.

## Did they act that way on their own?

We tested each policy in 4,096 fresh two-inlet currents for up to 48 decisions. For this table an outside observer kept only decisions where both current surfaces were harmful, the body had sampled both before and exactly one type of action would let it survive this step. Outcomes appear as **number of meals taken / eligible decisions**. The controlled columns are the hungry minus frail effects on one familiar site.

| Fit | Last reading (points) | Full history (points) | Waiting kills | Eating kills | Mean life |
|---|---:|---:|---:|---:|---:|
| 1, development | 2.25 | 98.59 | 269 / 269 | 69 / 1,405 | 31.32 |
| 2 | .01 | .14 | 5 / 480 | 0 / 1,620 | 32.67 |
| 3 | .10 | 1.49 | 13 / 454 | 1 / 1,651 | 33.06 |
| 4 | .08 | 96.90 | 170 / 171 | 20 / 1,635 | 31.69 |
| 5 | 37.72 | 92.19 | 193 / 207 | 14 / 2,008 | 32.01 |
| 6 | 11.41 | 92.24 | 257 / 274 | 5 / 2,303 | 34.29 |
| 7 | 36.71 | 81.86 | 179 / 206 | 7 / 2,317 | 34.30 |
| 8 | 1.24 | 97.58 | 155 / 155 | 15 / 1,639 | 31.73 |

Each follow-up fit has equal weight. Eating occurred on 68.18% of eligible decisions when waiting was lethal and .49% when eating was lethal. When at least one current surface had never been tried, the rates were 98.14% and 5.59%. The observer can track a surface through permutations. A body has to recognize it from a noisy spectrum. Prior sampling alone cannot show that recognition succeeded.

The waiting-kills situation with two tried surfaces occurred just .068 times per starting life. Each policy also affected how often it reached that situation. We cannot attribute differences in total survival to those decisions alone.

## Where did the lost time go?

The current is independent of the actions. An observer with perfect knowledge of the whole current can work backwards from decision 48. For each pair of reserves, [compute](../alife/analysis/survival.py) the best remaining survival under every available action. Charge each chosen action the difference from the best possible choice, assuming perfect play thereafter. The sum must equal the measured gap in **every** life. Neither the ledger nor the future is available to the actor.

| Treatment | Steps alive | Gap to 39.66 | Lost at avoidable death | Death immediately avoidable |
|---|---:|---:|---:|---:|
| Unfelt | 20.17 | 19.48 | 17.45 | 76.3% |
| Latent | 23.81 | 15.85 | 13.92 | 64.7% |
| Grounded | 23.92 | 15.74 | 13.57 | 64.4% |
| Immediate | 32.82 | 6.83 | 3.97 | 19.8% |

The final column uses all starting bodies. An immediately avoidable death has another action that keeps the body alive for at least one more step. Hidden outcomes can make that action impossible to identify with certainty.

Of the 6.83 steps lost by the immediate controller, 3.01 came from sampling a harmful surface when a harmless one was also present and 2.42 from waiting with a harmless option. Just 1.41 came from decisions with only harmful meals. This leaves a larger question about discovering which unfamiliar materials are worth trying.

## Reproduce

Use the [trained weights](../results/hunger/policies/). Fit numbers correspond to seeds 187101–187108 in order. The intervals use 32,768 paired resamples of the seven follow-up fits on fixed test cases. There were no undefined conditional rates in that set.

```bash
python -m alife.experiments.need --out results/need --audit
python -m tools.plot_need
```

The audit reconstructs the test schedules and survival ledger from stored commands. Replace `--audit` with `--reproduce` to rerun every controller on CPU, including the controlled probes.

---

**Related experiment** · [Can hunger make a moving animal risk another injury?](risk.md)
