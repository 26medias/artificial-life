# How much can one success change a life?

[Artificial Life](../README.md) · [Study 33 in the research log](README.md#33--can-a-single-early-exchange-change-a-later-habit) · [Glossary of experiments](../GLOSSARY.md#experiments)

> Two copies of an animal make the same attempt to take energy from a neighbor. In one copy the pump jams on that occasion. We can now follow how one piece of luck affects later habits.

Let a body try to withdraw energy from another. Make two copies of the world just as it acts. In one copy the pump works. In the other it jams for a single decision. Both bodies keep learning alongside four neighbors.

**A thousand decisions later, one success still influenced how often the body tried again.** When shown the same contact scene, the successful group tried with a mean probability of 63.8%, against 54.9% for the blocked group. An intervention on a single reading of the body's reserves reproduced most of that difference. We found little evidence for a lasting advantage in net energy.

[Design written before the runs](first-exchange-design.md) · [Experiment](../alife/experiments/first_exchange.py) · [Per-world results](../results/first-exchange/) · [Summary and intervals](../results/first-exchange/summary.json)

![Two pairs of closely tracking choices, the effects of changing flow and sensed outcome separately, and the spread of paired responses](../results/first-exchange/one-success.png)

## Inspect a single life

[Allow or block one withdrawal](https://26medias.github.io/artificial-life/inspect.html?record=exchange-success.json) · [Hide one success](https://26medias.github.io/artificial-life/inspect.html?record=exchange-sensing.json) · [Follow the body that lost energy](https://26medias.github.io/artificial-life/inspect.html?record=exchange-loss.json)

Try **Hide one success**. At tick 1 both copies have 512.233 energy. They sense different changes in reserves. The probability of trying to withdraw in the standard contact probe has already diverged, 48.2% versus 40.4%. Jump to **First different choice** at tick 4. Until that point the same random draws produced the same actions despite different probabilities. The final difference reaches 86.4 points in this pair, much larger than the average. The replays use the first qualifying individual in each role from a separate CPU batch.

Use **View** to switch from all stock to the local readings of a selected body. Compare scent with the first visible surface along each bearing. A body can pick up chemical traces where no surface is currently visible. The figures below the map and the timeline follow body 0 even when inspecting a neighbor.

## How the event arose

Each of six bodies learned movement and pump use through a [private actor and critic](exchange.md). They sampled nearby stock, chemical traces, light occlusion, motion and contact. The learner received a change in the body's energy. Nobody got a label for another individual, a successful transfer, a threat or a desirable action. The learning rule, sensory features, transfer mechanism and the importance of energy were designed. No offline training or inheritance was used.

We followed one fixed body in each of 4,096 worlds for up to 128 decisions. We used its first isolated encounter in which one participant successfully withdrew and the other left its pump idle. This could follow earlier offers, collisions or simultaneous attempts. A total of 1,427 focal bodies initiated the withdrawal and 1,820 lost energy. Another 849 worlds had no qualifying event. Mean event ticks were 43.95 and 52.68 respectively, counting from zero. The two roles arose through the participants' choices. We compare copies of the same life within each role.

When the pump worked, the payer lost .055 energy and the user received .0495. The pump cost .006 in both cases. We checked that the event's paths, positions, fields, food intake and effort stayed identical across copies. Separately, we changed which reserve reading went into the focal body's next update. Every other body continued to sense its actual reserves. The learner kept its true reserve as the baseline for the following update, preventing an artificial correction on the next tick.

## The experiment separated experience from energy

The table shows withdrawal probability at contact for the 1,427 bodies that tried to take energy. We read out copies of the learned policies at a center distance of .20, averaging over eight bearings with the same stock and no chemical trace. The test scenes never became part of the lives.

| Flow | Reserve change sensed once | 1 update | 64 | 256 | 512 | 1,024 |
|---|---|---:|---:|---:|---:|---:|
| Allowed | Success | 46.9% | 60.8% | 61.5% | 62.0% | 63.8% |
| Blocked | Failure | 38.4% | 52.3% | 53.3% | 53.9% | 54.9% |
| Allowed | Failure | 38.4% | 51.9% | 53.3% | 53.4% | 56.0% |
| Blocked | Success | 46.9% | 61.4% | 61.6% | 60.6% | 63.2% |

Both primary predictions held. With accurate sensing, success raised withdrawal probability by **8.47 percentage points** [8.24, 8.70] after one update and **8.09** [5.59, 10.56] after 512. The gap after 1,024 updates was 8.91 [6.46, 11.29].

| Change at the event | Difference in percentage points at 1,024 updates |
|---|---:|
| Change only the reading when energy flowed | +7.81 [5.39, 10.22] |
| Change only the reading when flow was blocked | +8.36 [5.95, 10.77] |
| Allow flow when the body sensed success either way | +0.56 [−1.77, 2.94] |
| Allow flow when the body sensed failure either way | +1.10 [−1.39, 3.66] |

At the first update the focal learning state, apart from the true reserve baseline, was identical between branches with the same reading. The physical effect could still arrive later through changes to a neighbor's behavior. These well-funded bodies could neither die nor reach storage limits. Access to the extra energy may matter more under scarcity.

## What changed in the shared world?

In the final 128 decisions the successful group tried to withdraw on 33.04% of ticks, compared with 28.12% after a jam. They successfully withdrew on 6.91% and 5.82% of ticks. Yet their difference in net energy per tick was only +.00001 [−.00023, +.00026]. The first event itself is excluded from these measures.

At the final contact probe, 836 individuals tried more frequently after success and 591 less frequently. The **mean absolute gap** grew from 8.54 to 35.82 points. Alternative lives could diverge substantially in either direction. A lasting average effect does not establish that the first update remained intact. A changed choice can affect what the body experiences next, reinforcing or reversing an initial advantage.

## What about the body that lost energy?

For the 1,820 focal bodies that left the pump idle, losing energy reduced the expected component of motion toward a surface at .33 distance by .0217 [−.0242, −.0194] immediately. At 1,024 updates the difference was +.0077 [−.0089, +.0241]. There is no clear evidence of lasting avoidance.

Surprisingly, loss also increased the tendency to **take** on contact by 4.45 points immediately and 2.53 [0.35, 4.76] at the final probe. The tendency to **offer** rose by 2.38 points immediately. Both alternatives may have gained probability because the learner penalized idleness. Distinguishing that mechanism from later changes in experience requires additional interventions. These measurements alone do not demonstrate fear, retaliation or recognition of an individual.

## Reproduce and audit

```bash
python -m unittest tests.test_event_alignment tests.test_first_exchange tests.test_exchange_recording
python -m examples.record_exchange
python -m alife.experiments.first_exchange --device cuda --resume
python -m alife.experiments.first_exchange --out results/first-exchange --audit
MPLBACKEND=Agg python -m tools.plot_first_exchange
```

The eight GPU batches used independent seeds for discovery and continuation. The [event recorder](../alife/analysis/events.py) collects the first qualifying transition separately for each world and starts all four continuations with a common new clock and random stream. A continuation is a new future, even for the unchanged branch. All six bodies update on every subsequent step. The event archive stores the original world and tick, counterpart, pump commands, both possible changes in reserves, probes and eight windows of free activity for each qualifying life.

Brackets give pointwise 95% percentile intervals from 8,192 resamples of whole qualifying worlds within each role, paired across branches, times and outcomes. They describe sampling variation in this environment. Secondary comparisons are exploratory. The archive audit checks event roles, transfer magnitudes, accounting identities, probe bounds, equality at the first update for matched readings and reproducibility of the summary. Testing the physical intervention itself requires simulation.

---

**Related experiment** · [Can an animal keep a habit when it meets strangers?](individuality.md)
