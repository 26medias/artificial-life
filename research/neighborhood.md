# Can an observer connect events on different parts of its eye?

[Artificial Life](../README.md) · [Study 103 in the research log](README.md#103--can-an-eye-connect-a-meal-with-an-injury-a-little-to-the-side) · [Glossary of senses](../GLOSSARY.md#senses)

> A neighbor and the meal it swallows might fall on adjacent parts of a watching creature’s eye. The watcher would have to connect something it saw in one direction with a change in appearance it saw in another.

**Yes.** A material crossed one part of the eye. A body reflected less light on a nearby part after absorbing it. The observer later had to decide whether to take that material itself. With access to nearby readings, it opened with probability **82.58%** after an intact recipient and **34.27%** after an injured one. A network that compared successive readings only at the same ray opened with probability **50.01%** in both cases.

[Design and development history](neighborhood-design.md) · [Training runs](../results/neighborhood/policies/) · [Individual tests and summary](../results/neighborhood/evaluation/)

![Every observer with local context shows a positive effect. Shuffling its rays reverses the sign. Looking progressively farther away from the original ray reduces the difference and eventually reverses it.](../results/neighborhood/neighborhood.png)

## Why separate the images?

The [previous observer](witness.md) could see a moving disc disappear and reveal a darkened surface behind it. One line of sight could contain both events. A small sideways displacement nearly eliminated discrimination. We wanted to know whether a change in how the network writes its memory could let it use a relation in space as well as time.

We displaced both paths sideways by .22 units. Each sign was drawn independently. A disc still reached its recipient on the second movement. At the two observed positions the edges of their apparent images had angular gaps of about 2.62° and 0.48°. A ray that saw the disc could never see the coating of its recipient at that bearing. Both feeders were visible before and after contact. We [checked the geometry against the physical eye](../tests/test_neighborhood.py).

One body suffered damage and reflected 80% less light. The other remained intact. The eye received six noisy bands on each of 64 rays, including background surfaces and empty space. The observer had no personal contact. After three frames of noise the body got its first offer. The same material approached from the same new bearing in two matched histories. In the first history it had left its earlier recipient intact and in the second it had caused damage. The two final images were identical.

## A difference in how the memory is written

Both networks learned an encoder and decoder, a way to address a private matrix, a function that writes to it and a motor that uses the current view and recalled values. Each body starts with an empty matrix. At each step all rays can propose an update about what they saw **one step earlier**.

- The point writer uses the current code at the same ray when deciding what to write.
- The neighborhood writer uses the mean of current codes at that ray and the four neighboring rays on each side. The full span between the outer bearings is 45°. The region wraps around the ring.

The earlier key stays local. The motor and readout still use the individual readings. Both writers have the same trainable parameter count. We supplied the spatial neighborhood. The learned part is how to use the contents of that neighborhood in memory and behavior. [Try it with a different receptor count](../FRAMEWORK.md#remember-what-followed-a-sensation).

We used the same initial weights, paired training scenes and action draws. Both methods ran 1,500 batches of 128 pairs. An observer gained one unit by opening to a helpful offer and lost one for a harmful offer. Refusal gave zero. No reward or label specified the meaning of another body's response. Matching opposite assignments of harm in the training batch was an experimental aid. It is unknown how readily the behavior would develop with independent scenes.

## What changed?

The primary comparison was the benefit of the neighborhood in the intact minus injured opening gap. It was **48.30 percentage points** [44.70, 51.31]. The neighborhood won in all eleven fresh starts. Its individual gaps ranged from 34.86 to 55.91 points. The point writer's mean gap was .000013 points. The mean sampled net gain per offer was .2422 for the neighborhood and −.00002 for the point writer. A policy that always accepted the helpful material and always refused the damaging one would earn .5.

| Neighborhood test | Open after intact | Open after injury | Gap in points, 95% interval |
|---|---:|---:|---:|
| Trained arrangement, .22 | 82.58% | 34.27% | 48.30 [44.70, 51.31] |
| Move the paths closer, .18 | 84.54% | 35.01% | 49.53 [45.84, 52.78] |
| Align the paths | 87.03% | 39.32% | 47.71 [44.35, 50.56] |
| 32 rays | 81.54% | 31.10% | 50.44 [46.04, 54.20] |
| 128 rays | 86.60% | 33.91% | 52.69 [49.27, 55.83] |
| 15 intervening frames | 67.77% | 24.59% | 43.19 [39.71, 45.97] |
| Rotate recipients after contact | 26.41% | 25.52% | 0.89 [0.52, 1.35] |
| Unrelated earlier materials | 24.21% | 24.29% | −0.08 [−0.48, 0.36] |
| Shuffle the eye | 17.31% | 25.15% | −7.84 [−8.72, −6.97] |
| Hide injury | 77.66% | 77.66% | 0 exactly |
| Clear the matrix | 1.55% | 1.55% | 0 exactly |
| Swap the matrices | 34.27% | 82.58% | −48.30 [−51.31, −44.70] |
| Dim the intact recipient instead | 34.27% | 82.58% | −48.30 [−51.31, −44.70] |

A change in resolution preserved the angular span of the neighborhood. No network was retrained for these tests. Keeping the optical response hidden and erasing memory both removed discrimination. They left very different propensities to open. A zero gap alone cannot distinguish those responses.

## Why did the shuffle make things worse?

We sent the complete noisy history of ray `13i mod 64` to receptor `i`. This preserves every reading over time at its new location. It breaks up groups of adjacent rays. The point writer processes each bearing in the same way before combining them symmetrically. The largest change in any of its predictions was below .00000006. For the neighborhood writer the **average absolute change** was .5577 in probability. The gap fell by 56.14 points [51.98, 59.74]. Every fit was more likely to open for the harmful material in this condition.

The shuffle creates a particular pattern of connections. Some earlier readings can now be grouped with the wrong recipient's subsequent appearance. We [specified a further check](neighborhood-design.md#an-exploratory-check-after-the-eleven-follow-ups) after seeing this effect.

We kept the same images, motor draws and weights. The [intervention](../tools/inspect_neighborhood.py) moved only the region from which the writer obtains current codes. The earlier key stays put. At a half turn the writer looks across the eye, often toward the other recipient.

| Rotation of the current region | Opening gap in percentage points |
|---|---:|
| 0° | 48.30 |
| 22.5° | 21.52 |
| 45° | 2.34 |
| 67.5° | 0.47 |
| 90° | 0.63 |
| 112.5° | −1.17 |
| 135° | −3.88 |
| 157.5° | −7.24 |
| 180° | −10.67 |

At zero displacement every prediction matched the original exactly. At a quarter turn the gap was 0.63 points [0.30, 0.96]. At a half turn it was −10.67 [−11.76, −9.38], with a negative gap in all eleven fits. We averaged opposite directions at each magnitude where they were distinct. All [signed results](../results/neighborhood/shift/summary.json) are available.

The network is sensitive to which earlier and later sensations can enter the same write. A wrong association can be worse than a missing one. We have not identified the specific rays responsible for every shuffled decision. A learned optical association in this setting also leaves open whether the body distinguishes individuals, understands injury or could do this in a moving crowd.

## Reproduce

The development start 247101 is in the archives and excluded from the estimates. Each of 247102–247112 used 2,048 new pairs in eight batches. We averaged paired differences within each start and resampled eleven whole starts 32,768 times. The intervals are descriptive and pointwise. The primary and secondary tests used seed 248201. The exploratory shift analysis used 248202.

Check both training archives, every test pair, the additional shifted predictions and the summaries on CPU.

```bash
python -m unittest tests.test_neighborhood
python -m alife.experiments.neighborhood --out results/neighborhood/policies --audit
python -m alife.experiments.evaluate_neighborhood --out results/neighborhood/evaluation --audit
python -m tools.inspect_neighborhood --audit
python -m tools.plot_neighborhood
```

Train and evaluate in a new directory on CUDA.

```bash
p=runs/neighborhood
python -m alife.experiments.neighborhood --device cuda --graph --out "$p/policies"
python -m alife.experiments.evaluate_neighborhood --device cuda --policies "$p/policies" --out "$p/evaluation"
python -m tools.inspect_neighborhood --device cuda --root "$p" --out "$p/shift"
```

To repeat against the archived records, use `p=results/neighborhood` and add `--reproduce` to each of the three commands. Exact replay depends on the random streams and numerical environment. We repeated training, the paired tests and the later context shifts on the original RTX 3080.

---

**Related experiment** · [Can a creature learn what to avoid by watching a neighbor get hurt?](witness.md)
