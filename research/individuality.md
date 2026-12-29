# A learned habit persisted with unfamiliar neighbors

[Artificial Life](../README.md) · [Study 31 in the research log](README.md#31--can-an-animal-keep-a-habit-when-it-meets-strangers) · [Glossary of learning](../GLOSSARY.md#learning)

> Some animals often try to draw energy from neighbors, others rarely do. Copy an individual and send its copies to different crowds. If their habits still match, we can examine what traveled with them.

Two copies of the same individual met different groups of strangers and kept learning for 512 decisions. In the final 128 steps, how often one copy tried to take energy still predicted how often its counterpart did. The correlation across contexts was **.665**. When both copies started with their learned weights erased, the correlation was **−.011**. Whether the individual gained a lot of energy was much less repeatable.

[Design](individuality-design.md) · [Code](../alife/experiments/individuality.py) · [All weights and trials](../results/individuality/) · [Summary with world-level differences](../results/individuality/summary.json)

![Within-group advantage from matching motor and pump weights, paired behavior among strangers, and decline in repeatability over time](../results/individuality/persistence.png)

## Replicating the differences

In an [earlier experiment](exchange.md), initially identical bodies developed very different ways of using an energy pump. They could give, take or leave it idle. Six bodies shared a field for 1,024 decisions. Each individual learned both movement and pump use from its own change in reserve. No behavior was rewarded by name.

We repeated that experience in 256 new source worlds. In a standard scene with the other body close enough to reach in one move, the correlation between a learner's withdrawal probability and its expected movement toward the body was +.472, close to the earlier +.475. At contact, withdrawal probabilities ranged from a lower quartile of 4.45% to an upper quartile of 87.59%.

A shared environment could make everyone in one field behave differently from everyone in another field. So we also subtracted each group of six learners' own mean before comparing them. The correlation was +.536 and mean within-group covariance was **+.0396 [.0353, .0440]**. Learners that were more inclined to take than their original neighbors also tended to approach more readily.

## Swapping one learned skill

Do the two parts of an individual's learned policy work especially well together? We trained two additional sets of groups independently. For each source individual we made two fresh worlds. Each contained five unfamiliar bodies from one of these sets. In each context we paired all six source movement policies with all six pump policies from the same original group. There was one physical source individual per world. The other five were always strangers.

For this test only, we held the weights fixed and ran each combination for 256 ticks. All six pump alternatives for the same motor had identical draws, paths, contacts, stock intake, injury from neighbors and partner commands. The simulation checked these at each decision. It also ran the original pairings separately to verify that the diagonal in the 6 × 6 comparison reproduced them exactly. There were 18,432 combinations across the two contexts, excluding those identity checks.

| Focal outcome per step | Own pair | Five other pairings |
|---|---:|---:|
| Contact | 10.12% | 10.12% |
| Attempts to take | 25.26% | 24.92% |
| Successful withdrawals | 5.60% | 4.79% |
| Offers | 2.24% | 2.27% |
| Stock intake × 1,000 | 27.46 | 27.46 |
| Net energy × 1,000 | 12.59 | 12.21 |

The original pairing improved mean net energy by **.384 [.320, .455]** in these scaled units. That is about 3.1% of the swapped mean. The contrast favored the original combination in 216 of 256 source groups. Every pump and motor appears equally often in the two averages. A pump that works well with every motor would not by itself produce an advantage.

Successful withdrawals increased by .81 percentage points [.68, .96]. Because transfer dissipates energy, the mean effect across all six bodies was slightly negative, −.0105 [−.0124, −.0086] in the same scaled units. The individual gains have a different sign from the collective effect.

## Did the habit last under new experience?

We then let all six bodies in each fresh world continue to learn. We kept the actor and critic coefficients but cleared their traces, preceding predictions and other memory. A matched control erased the focal individual's coefficients as well. Everyone started in a new physical body with a fresh reserve. Each original individual encountered independent settings A and B. Different individuals from the same source group met the same five strangers within a setting but had separate physical worlds, starting draws and later interactions.

The table shows cross-context correlations after centering within the original group of six in each setting. Only the last column erases focal weights.

| Decisions with new neighbors | Withdrawal attempts | Successful withdrawals | Contact | Net intake | Attempts after erasure |
|---|---:|---:|---:|---:|---:|
| 1–128 | .881 | .530 | .308 | .056 | −.048 |
| 129–256 | .781 | .500 | .255 | .008 | −.039 |
| 257–384 | .720 | .417 | .181 | .047 | −.014 |
| 385–512 | .665 | .419 | .203 | .034 | −.011 |

The planned statistic was covariance of the withdrawal frequencies during the last window. It was .02548 with the readouts carried forward and −.00085 after erasure. The difference was **+.02632 [.02099, .03171]**. We use covariance for the test because erasure could affect the spread of behavior as well as its consistency. The window means were 21.7% and 31.2% respectively.

An individual can retain a recognizable tendency while its consequences depend on its surroundings. The correlation weakened over time. We have evidence for a history effect across the tested interval. How long it persists, what early experience caused it, and how it would affect descendants remain open.

## Reproduce and audit

```bash
python -m unittest tests.test_individuality
python -m alife.experiments.individuality --out runs/individuality --resume
python -m alife.experiments.individuality --out results/individuality --audit
MPLBACKEND=Agg python -m tools.plot_individuality
```

Each independent unit includes one source population, two partner populations and both test contexts. Brackets give descriptive 95% percentile intervals using 32,768 paired resamples of those 256 units. Effects were computed within each unit before resampling. No source groups were selected based on their initial preferences. The published runs use CPU simulation. The audit reconstructs the scene probes and checks the saved weights, energy identities, paired factorial outcomes and reported estimates. Rerun the trials to check the trajectories and original pairings step by step.

---

**Related experiment** · [Can a single early exchange change a later habit?](first-exchange.md)
