# Can one injury teach a moving body to escape?

[Artificial Life](../README.md) · [Study 53 in the research log](README.md#53--is-one-injury-enough-to-learn-to-dodge) · [Glossary of senses](../GLOSSARY.md#senses)

> An animal sees an object coming back after a painful touch. Its eyes measure light. It has to work out motion from the changing picture and use personal experience to tell whether getting hit would be bad.

A surface strikes a stationary body once. We let the body move when the same material comes back from a different direction. This time the body can see only bands of light on its retina. It has to use its own memory to know whether contact helped or hurt.

**After one injury, bodies that processed four images together escaped 85.9% of direct repeat approaches. Bodies that processed one image at a time escaped 24.0%.** Both had working memory. Both made contact every time after a gain. After an injury from a different material, both still made contact more than 99% of the time.

[Compare gain with injury](https://26medias.github.io/artificial-life/inspect.html?record=escape-conditioning.json) · [Hide the early images](https://26medias.github.io/artificial-life/inspect.html?record=escape-preview.json) · [Design and pilot](escape-design.md) · [All observations](../results/escape/evaluation/)

![Contact after gain and injury, effects of the path, and net outcomes in free lives across eight policies](../results/escape/evaluation/escape.png)

## What the body learned

We trained a general ability to use past contacts. A [stationary eye](looming.md) first learned to encode images and forecast contact. We froze it, placed it on a moving body and trained the rest of the controller by reinforcement learning. It could rest or move in eight directions. Training rewarded net gains after injuries and movement costs. No rule specified where to move.

Each of the four materials received a new random effect at the start of each life. The body could see a noisy version of the signature its skin would later feel. It had no input for range, object speed or the consequences of a possible contact. It could write an association and update private weights from actual contact. Its recurrent state and four internal concentrations could also change.

We copied each initial encounter into two branches. Only the sign of the first contact changed. After eight empty ticks and three images of the new path, the body could act freely for 14 ticks. The same random draws sampled its actions in both branches. Without a prior contact every direct approach hit.

| Chance of contact on a direct approach | Four images | Single image |
|---|---:|---:|
| Same material after a gain | 100% | 100% |
| Same material after an injury | 14.1% | 76.0% |
| New material after a gain | 100% | 100% |
| New material after an injury | 99.7% | 100.0% |
| Same material after injury, both association pathways muted | 100% | 100% |
| Same, with four copies of the latest image | 60.8% | 76.0% |
| Same, with the forecast outputs hidden | 12.0% | 69.6% |
| Same, with regulation silenced | 12.9% | 72.5% |

Each intervention starts separately at the first image of the return. The specificity measure subtracts the effect of injury on a novel material from the effect on a familiar one. The difference between eyes was **61.6 percentage points** [48.7, 73.0]. All eight pairs favored the four-image eye. Suppressing both associative recall and the private plastic map erased avoidance even though working memory remained available. The experiment cannot separate the roles of those two pathways.

A [follow-up moved each kind of memory separately](recall.md). The contact record carried most of the change in escape. In the [paired replay](https://26medias.github.io/artificial-life/inspect.html?record=recall.json) both bodies were injured and only the record changes.

## What the body saw before it moved

At the first free decision the same 64 rays and six bands could belong to an approaching surface, a retreating one, or one on a path that would miss a resting body by .045. We checked the images for exact equality. Only earlier views could reveal the difference.

| First choice after injury | Four, approaching | Four, retreating | Single, approaching | Single, retreating |
|---|---:|---:|---:|---:|
| Probability of moving | 69.9% | 11.4% | 45.8% | 43.0% |
| Expected step toward surface, signed | −.511 | −.062 | −.409 | −.383 |
| Expected sideways step, absolute | .388 | .087 | .158 | .149 |
| Mean active steps over first four ticks | 3.52 | .26 | 3.25 | .55 |
| Drive trained to report recent injury | .014 | .093 | .010 | .124 |
| Corresponding concentration | .056 | .109 | .058 | .132 |

Step components use one full motor step as the unit and include rest. The approach–retreat difference in movement probability was 55.7 points larger with four images [38.9, 72.1]. Over the next few decisions even the snapshot controllers moved much less during retreats.

The channel trained to report injury was *lower* on approach. Clearing the concentrations and stopping regulation during the return left avoidance intact. Earlier signals could still have influenced the private memory. This is evidence for **conditioned avoidance**. It gives little support to a claim that an anticipatory fear signal caused escape. [An interrupted approach](aftereffect.md) tests for a more persistent effect.

## When escape fails

| Direct return after injury | Speed | Distance at first choice | Four images hit | Single image hit |
|---|---:|---:|---:|---:|
| Slow | .075 | .50 | 0.1% | <0.1% |
| Ordinary | .12 | .68 | 14.1% | 76.0% |
| Ordinary, no preview | .12 | .68 | 25.6% | 76.8% |
| Fast | .18 | .92 | 55.6% | 99.1% |
| Fast, no preview | .18 | .75 | 75.5% | 99.6% |

The first, second and fourth rows allow four ticks to contact from rest. Speed .18 exceeds the .15 training maximum. Removing the three early images at ordinary speed increased contact by 11.5 points [3.3, 20.9] for four-image controllers. The two fast conditions also differ in initial distance.

One body avoided every ordinary direct impact yet steered into 97.7% of passes that would have missed. We measured misses on just one side in this test. [Reflecting the path](passing.md) revealed another controller with the opposite habit.

| Actor seed | Direct hit, four / single | Fast hit, four / single | Near miss becomes hit, four / single | Free net, four / single |
|---|---:|---:|---:|---:|
| 161011 | .356 / .751 | .950 / .987 | .000 / .000 | 1.494 / 1.189 |
| 161017 | .339 / .713 | .923 / .986 | .001 / .000 | 1.515 / 1.204 |
| 161029 | .030 / .755 | .514 / .986 | .001 / .000 | 1.824 / 1.169 |
| 161037 | .000 / .787 | .005 / .997 | .977 / .000 | 1.618 / 1.175 |
| 161049 | .044 / .845 | .598 / .998 | .000 / .000 | 1.528 / 1.182 |
| 161061 | .000 / .684 | .000 / .982 | .000 / .000 | 1.379 / 1.206 |
| 161071 | .031 / .804 | .576 / .998 | .000 / .000 | 1.739 / 1.283 |
| 161079 | .327 / .740 | .880 / .991 | .000 / .000 | 1.580 / 1.256 |

## Free lives

In 96-tick lives with no forced contacts or pauses, the four-image controllers gained .056 more, suffered .195 fewer injuries and spent .126 less on movement. All eight training pairs improved in net return. The probability of avoiding *all* injuries barely changed, from 11.2% to 10.9%.

| Net gain per life | Four images | Single image | Paired difference [95% interval] |
|---|---:|---:|---:|
| Ordinary releases | 1.585 | 1.208 | +.377 [.291, .475] |
| Twice as many surfaces | 1.588 | 1.264 | +.324 [.225, .430] |
| Motor inertia .65 | 1.303 | .876 | +.428 [.351, .514] |
| All surfaces drift freely | −.001 | −.026 | +.025 [.008, .038] |

The advantage nearly vanished when the world stopped launching surfaces near the body. In ordinary lives, always resting earned .014 and random actions −1.318. Four-image controllers earned 1.128 with repeated snapshots, 1.399 without direct forecasts, 1.556 without regulation and −.036 without either association pathway. Intact regulation added .029 [.016, .048] and intact associations added 1.620 [1.519, 1.733]. These interventions can also change which encounters happen.

The controlled test measures decisions about a particular surface. The free test measures income over a fixed time. [In a population](competition.md), residents must also stay alive and reproduce while others compete for the same resources.

## Reproduce

We averaged 1,024 matched pairs and 2,048 free lives per condition per fitted controller. Intervals use 32,768 paired resamples of eight training seeds. The [design](escape-design.md) records the pilot, which used the first eye with a different actor. Omitting that pair gives a specificity advantage of 64.8 points [52.2, 76.2], a motion advantage of 59.0 points [40.3, 76.0] and a free net advantage of .387 [.291, .497]. The replays are selected illustrations from a separate seed.

Verify the [saved policies](../results/escape/policies/) and recalculate the [summary](../results/escape/evaluation/summary.json) from the stored trials on CPU.

```bash
python -m alife.experiments.escape --out results/escape/policies --audit
python -m alife.experiments.evaluate_escape --root results/escape/policies --out results/escape/evaluation --audit
python -m tools.plot_escape
python -m examples.record_escape --out runs/escape-view
```

Retrain in a separate directory using the frozen eyes and rerun the evaluation. On CPU, omit `--device cuda` and `--graph`.

```bash
python -m alife.experiments.escape --device cuda --graph --resume
python -m alife.experiments.evaluate_escape --device cuda --resume
```

---

**Related experiment** · [Which memory tells a creature to dodge?](recall.md)
