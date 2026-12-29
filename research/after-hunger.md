# Does the body keep acting hungry after its reserves recover?

[Artificial Life](../README.md) · [Study 89 in the research log](README.md#89--how-long-does-a-creature-keep-acting-hungry-after-a-meal) · [Glossary of brains and memory](../GLOSSARY.md#brains-and-memory)

> Two animals can be equally healthy and well fed right now, even if one was recently starving and the other injured. The brain carries slow internal signals. Here we can exchange those signals and watch the next risky choice.

**Briefly.** A previously hungry body took a familiar harmful meal 14.93 percentage points more often than a previously vulnerable copy immediately after recovery. After three identical sensory frames the difference had fallen to **1.21 points**. At that delay, exchanging just the four circulating concentrations made each copy reproduce the other's actions.

[Design](after-hunger-design.md) · [State exchange](../alife/analysis/satiation.py) · [Measurements](../results/after-hunger/) · [Estimates](../results/after-hunger/summary.json)

![The difference in first movement probabilities and subsequent contact declines as copies receive more identical frames. At immediate release both past frames and concentrations contribute.](../results/after-hunger/after-hunger.png)

## Hold the present fixed

In the [visual risk experiment](risk.md), an immediate need could change a body's response to an approaching material. Here we give two copies identical current readings. Each experienced the same first contact, with the same material and outcome. During a forced wait one copy spent four steps with very little energy and the other spent them with very little integrity. We then restored their reserves. Both reached the new approach with 13 energy units and 18 integrity units. Neither had to take the meal to live through the next eight decisions.

For each comparison the two bodies have the same age, visual history, intake, contact memory, position and future draws. We vary how many common steps lie between restoration and the approach. The neural weights stay fixed. This artificial recovery lets us change one part of an individual's past independently of where it now stands.

## The difference shrinks quickly

For each delay, count contacts during the eight free decisions after an earlier injury. The first two percentages use the buffered controller. The next column subtracts the second from the first, in points. The last column uses a separately trained instant version with recurrent feedback but no passive accumulation.

| Common steps | Previously hungry | Previously vulnerable | Buffered difference, 95% interval | Instant difference |
|---:|---:|---:|---:|---:|
| 0 | 67.37% | 52.44% | +14.93 [7.92, 23.01] | +3.96 |
| 1 | 61.20% | 55.06% | +6.14 [2.33, 10.92] | +0.49 |
| 3 | 57.65% | 56.43% | +1.21 [0.28, 2.27] | −0.03 |
| 7 | 56.84% | 56.45% | +0.39 [−0.40, 1.41] | 0.00 |
| 11 | 56.81% | 56.42% | +0.39 [0.07, 0.70] | 0.00 |

The planned comparison used three common steps. Among 7,168 paired approaches, earlier hunger produced contact in **217 pairs** where the other body avoided it and prevented contact in **130 pairs** where the other touched. The difference is 87 contacts. The seven fits varied substantially.

| Training seed | 197017 | 197029 | 197037 | 197049 | 197061 | 197071 | 197079 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Net contacts per 1,024 | +8 | −5 | +8 | +37 | +5 | +4 | +30 |

The instant version gave two fewer contacts across all seven fits at that delay. The difference between buffered and instant effects was 1.24 points [0.28, 2.32]. Training can change how a controller uses its inputs, so this comparison cannot isolate a specific passive decay constant. With reserve sensors clamped during both training and testing there was no difference at any delay. The [development controller](../results/after-hunger/buffered-197011.json.gz) gave five extra contacts at the primary delay and remains separate.

## What carried the past?

At immediate release, the regulator could still read the earlier levels in its three-frame history. We exchanged either that history, the four concentrations, or both. Averaging the effect of replacing each part across both settings of the other attributed **9.97 points** [5.87, 15.07] to the frame history and **4.96** [1.93, 8.20] to the concentrations. The two terms add up to the full effect. The split averages over any interaction.

After three common steps the stored frames agreed exactly. We checked every physical field and every other memory field apart from the last neural drive and the concentrations. The regulator replaces the drive before it acts. Switching the concentrations alone recovered the opposite trajectory for all eight commands, reserves and contact times. We required exact agreement for those outcomes and allowed a difference of twice float32 machine epsilon for movement probabilities. This shows how a small difference in the past can change the future through this particular circuit.

## A change in movement can be hard to see in contact counts

At three steps, the first movement distributions differed by .047 in total variation after injury. Relative to the vulnerable history the hungry history raised expected thrust toward the approaching disc by .055 of one full command. After a harmless first contact these differences were larger, .079 and .089. Yet both copies reached a harmless meal in more than 99.7% of trials, with a difference of just 0.07 points. Different first movements can still lead to the same meal.

The comparison uses two different past deficits. It cannot tell us which history accounts for most of the difference relative to an undisturbed body. Nor does this forced recovery establish a survival advantage for persistence.

## Reproduce

Use the [repository environment](../README.md#reproduce), [visual policies](../results/risk/policies/), their [frozen encoders](../results/looming/policies/) and the [paired trials](../results/after-hunger/). We used 1,024 approaches per fit and delay with matched scenes and draws. Pointwise 95% intervals resample the seven follow-up fits 32,768 times. Only the buffered injury comparison after three common steps was primary.

```bash
python -m unittest tests.test_after_hunger
python -m alife.experiments.after_hunger --out results/after-hunger --audit
python -m alife.experiments.after_hunger --out results/after-hunger --device cuda --reproduce
python -m tools.plot_after_hunger
```

The audit checks the recorded movements against contact geometry, the probability comparisons and the state exchanges. The CUDA reproduction also checks every private field before each exchange and the post-exchange reserve trajectory.

---

**Related experiment** · [Can hunger make a moving animal risk another injury?](risk.md)
