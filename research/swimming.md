# Does longer training make a bite warning more useful?

[Rewind a swimmer’s training](https://26medias.github.io/artificial-life/brain.html#training) · [How the brain is built](../README.md#how-did-pip-learn-to-swim) · [Plan before the seven follow-up tests](swimming-design.md) · [Research log](README.md#119--does-longer-training-make-a-bite-warning-more-useful)

Watch a swimmer dodge an animal that bit it before. Did it recognize the danger? Maybe it would dodge anything that came near.

We saved 13 versions of each brain as it learned to swim. Halfway through training, **all 1,792 swimmers escaped**. Then we removed just the record of the bite and tried again. **All 1,792 still escaped.** Later, hundreds depended on the warning to get away.

[![On the left, training survival climbs from about 33 to 50 steps. On the right the success rate with the warning reaches 100% early. The rate without the warning reaches 100% twice and falls to 72% at the end.](../results/swimming/swimming.png)](https://26medias.github.io/artificial-life/brain.html?updates=600#training)

**Read the space between the two lines.** The green line is what an observer sees with the animal’s memory intact. The orange line shows how often a copy without the bite record escapes. When the lines touch at the top, a successful escape tells us very little about the role of memory.

## Try it with Pip

[Open the training controls](https://26medias.github.io/artificial-life/brain.html#training). In this example the red biter starts on the left. Its dashed trail shows where it attacks. The pale line follows the swimmer. Each button loads a different set of connections saved during a single training run.

| Button | What happens in pond 87? |
| --- | --- |
| [First swim](https://26medias.github.io/artificial-life/brain.html?updates=0#training) | The eye is trained. Steering still has random weights. Both get bitten. |
| [Halfway](https://26medias.github.io/artificial-life/brain.html?updates=600#training) | Both escape. The memory changes the first push, even though the outcome is the same. |
| [Near the end](https://26medias.github.io/artificial-life/brain.html?updates=1100#training) | The copy that remembers escapes. Its twin gets caught on move 28. |
| [Final brain](https://26medias.github.io/artificial-life/brain.html?updates=1200#training) | Forgetting still costs an escape. This time the biter takes 36 moves to catch up. |

Pip was the development case. The main comparison uses **seven other brains**, A through G. Each learned independently, including its eye. We had already tested their final versions in [a different chase](timing.md). We wrote down [the new test](https://github.com/26medias/artificial-life/commit/d510e45) after seeing Pip’s example and before running this comparison on the others.

## What did they learn?

<a href="../FRAMEWORK.md#how-a-trained-brain-reaches-a-simulation">
  <picture>
    <source media="(max-width: 680px)" srcset="../results/guide/narrow/swim.png">
    <img src="../results/guide/swim.png" alt="The two training stages, the exported network and a swimmer that acquires its own memory of a bite.">
  </picture>
</a>

The [eye](looming.md) learned to predict contact from four images. Then we froze it. We gave each new animal a way to record what it touched, a network to adjust four internal signals and a way to steer. We rewarded [staying alive](risk.md) with a small bonus for exploring different actions. Some meals injured the animal as well as feeding it.

A training **update** adjusts the connections after 128 practice lives of up to 64 decisions. A score is the average number of steps alive during the last 25 updates, excluding a step that killed the body. We first trained for 400 updates and then extended that to 1,200. Those two points gave us a natural comparison.

The test takes place in another world. Swimming takes time, a body can coast and a biter gives no food. Each swimmer gets a single controlled injury while held still. We release two copies with identical energy, health, internal signals, pose and view. Each faces the same biter for up to 39 decisions. Only one has the entry for that bite. Each brain faces 256 approaches. All the connections stay fixed during the test.

## Does a higher training score tell us when a memory will help?

For each brain, subtract the escape rate without the entry from the rate with it. The result is the **extra escapes per hundred** that keeping the warning gives us. Positive numbers favor remembering.

| Brain | Training survival at 400 → 1,200 | Extra escapes per hundred at 400 → 1,200 | Change |
| --- | ---: | ---: | ---: |
| [A](https://26medias.github.io/artificial-life/brain.html?network=197017&updates=1200#training) | 40.4 → 51.0 | 0.0 → 100.0 | +100.0 |
| [B](https://26medias.github.io/artificial-life/brain.html?network=197029&updates=1200#training) | 38.1 → 43.6 | 63.3 → 52.7 | −10.5 |
| [C](https://26medias.github.io/artificial-life/brain.html?network=197037&updates=1200#training) | 39.6 → 51.0 | 0.0 → 0.0 | 0.0 |
| [D](https://26medias.github.io/artificial-life/brain.html?network=197049&updates=1200#training) | 40.4 → 51.3 | 0.0 → 0.0 | 0.0 |
| [E](https://26medias.github.io/artificial-life/brain.html?network=197061&updates=1200#training) | 39.4 → 50.2 | 16.8 → 0.0 | −16.8 |
| [F](https://26medias.github.io/artificial-life/brain.html?network=197071&updates=1200#training) | 37.3 → 49.9 | 1.6 → 0.0 | −1.6 |
| [G](https://26medias.github.io/artificial-life/brain.html?network=197079&updates=1200#training) | 38.0 → 51.2 | 0.4 → 41.4 | +41.0 |

All seven improved their training score, by **10.72 steps** on average. The value of the warning increased for two brains, decreased for three and stayed at zero for two. The average increase was **16.02 percentage points**. A 95% interval from resampling the seven whole training histories runs from **−7.42 to +46.99**. That wide range includes a decline. A’s 100-point swing has a large influence on the mean.

We also checked every adjacent pair of stages with training scores. Training survival rose in 71 of those 77 comparisons. In 20 of those 71 the warning’s advantage shrank. **Every time, the copy without the warning had improved.** The intact copy was already escaping every time in those comparisons. A smaller advantage needn’t mean an animal has lost a skill. These comparisons reuse the same networks.

## Look at movement too

We measured how much of the first requested push pointed directly away from the biter. A request of +1 is full strength away, zero has no component along that line and −1 is full strength toward the biter. The body still has to turn. This is the number under each swimmer in the replay.

At 600 updates the warning increased this push by **0.26** on average and changed no escape outcomes. The chase was easy enough for both copies. At 1,100 updates the difference in push was smaller, **0.20**, but the warning saved 784 swimmers. A turn can come later in the chase, and a small difference can be enough for one swimmer to clear the jaws.

<details>
<summary>Paired outcomes for all thirteen stages</summary>

Each row covers seven brains × 256 starts, with one pair of swimmers per start. A new animal starts at each stage.

| Updates | Only the one that remembers escapes | Only the one that forgets escapes | Both escape | Both bitten |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 0 | 0 | 0 | 1,792 |
| 100 | 376 | 6 | 1,303 | 107 |
| 200 | 534 | 0 | 1,258 | 0 |
| 300 | 719 | 0 | 1,073 | 0 |
| 400 | 210 | 0 | 1,582 | 0 |
| 500 | 0 | 0 | 1,792 | 0 |
| 600 | 0 | 0 | 1,792 | 0 |
| 700 | 320 | 0 | 1,472 | 0 |
| 800 | 292 | 0 | 1,500 | 0 |
| 900 | 624 | 0 | 1,168 | 0 |
| 1,000 | 425 | 0 | 1,367 | 0 |
| 1,100 | 784 | 0 | 1,008 | 0 |
| 1,200 | 497 | 0 | 1,295 | 0 |

</details>

### A problem with giving a swimmer a fresh start

A escaped every isolated return at the final stage. Yet this was the very network that escaped **none of 254 eligible returns** in [the earlier pond study](timing.md). The opening meal, first attack, starting pose, health, energy, internal signals and ponds differed. We [planned a test of those internal signals](second-chances-design.md) to see how much of this failure we could reproduce by changing one part of an animal’s state. In [the follow-up](second-chances.md), we could lose 221 escapes simply by adding four quiet seconds before the first encounter. [Try it with A and Pip](https://26medias.github.io/artificial-life/brain.html#signals).

## Reproduce

[Saved networks](../docs/brains/swimming/) · [Individual trials](../results/swimming/trials.json.gz) · [Per-stage measurements](../results/swimming/stages.csv) · [Changes by network](../results/swimming/changes.csv) · [Summary](../results/swimming/summary.json)

The [creature kit](https://26medias.github.io/artificial-life/creature-kit.zip) includes the individual test. The analysis needs the full checkout, [Python environment](../README.md#reproduce), figure packages and Node 24.

```bash
node examples/swimming.cjs 87 197011
python -m tools.swim_checkpoints
python -m tools.swimming_report --check
python -m tools.swimming_report --check --replay
python -m tools.plot_swimming
```

The first Python command checks the source digests, training curves, initial and final networks and all intermediate array shapes and values for finiteness. The second rebuilds the statistics from saved trials. The replay runs all 53,248 chases, including Pip. In the compressed JSON each row within a stage contains two signed step numbers followed by the two first pushes. Positive steps mean escape. The first column in each pair keeps the memory (`a` in the CSV), the second erases it (`b`). Rows cover 42001–42256 in order.

To recover the intermediate connections from scratch on the original RTX 3080, use `python -m tools.swim_checkpoints --mode repeat`. We ran this training twice and checked the original 48 reports, the final weights and all intermediate exports. Other machines and library versions can diverge during training. The shared visual network comes from [the archived eye](../results/looming/policies/). No optimizer runs during browser playback.
