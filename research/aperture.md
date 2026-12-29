# Can an organism learn when and where to take a second look?

[Artificial Life](../README.md) · [Study 52 in the research log](README.md#52--can-an-eye-learn-where-to-take-a-second-look) · [Glossary of senses](../GLOSSARY.md#senses)

> Hold a finger in front of a distant tree and move your head sideways. The finger appears to shift more. The simulated eye can choose a new viewpoint to help tell which of two similar-looking approaches will end in a collision.

[Move the eye in your browser](https://26medias.github.io/artificial-life/aperture.html) · [Design and pilots](aperture-design.md) · [Python example](../examples/viewpoint.py) · [Measurements](../results/aperture/evaluation/)

A small surface close to the body and a larger one farther away can leave exactly the same four images on a [fixed eye](looming.md). One will touch the body in the next five ticks. Can an organism work out which one by choosing a new viewpoint?

**Training with close calls made the choice useful.** The eye moved to a view that ranked the coming contact higher on 96.3% of clear pairs. A random shift reached 69.9%. On ordinary scenes the eye trained exclusively on those scenes made better forecasts and took fewer extra measurements.

![Pair ranking, reduction in total loss and fraction of extra measurements for both training distributions](../results/aperture/evaluation/aperture.png)

## Try one decision

[Open the experiment](https://26medias.github.io/artificial-life/aperture.html) at 74°. At the center the eye assigns both scenes a 46.7% chance of contact. It chooses to move east. Only two of 64 rays differ between the new images. The two predictions separate to 93.0% and 17.0%. The near surface touches after 4.75 ticks, the far one after 5.28. Switch training, choose a direction yourself or raise the price above the controller’s best estimate. This illustration uses the first trained pair. All measurements below include eight pairs.

## What the organism learns

The body stays still. Its eye receives six bands along each ray. It can reuse the last panorama at the center for free or sample again .08 units from the center at any of eight bearings. Time stands still during this choice. The new image carries the displacement of the receptor, so the eye can relate the change to its own movement.

We trained an [encoder and decoder](../alife/neural/looming.py) to reconstruct its inputs and forecast skin contact. We froze this model, sampled one displacement per new training scene and measured how much it reduced the log loss for the actual contact outcome. A [second network](../alife/experiments/aperture.py) learned to estimate this improvement using the original view history and the candidate displacement. It must commit before the sensor supplies the new view. It stays at the center if no estimate beats the price.

One training distribution consists of ordinary scenes with moving surfaces. The other devotes a third of training to close calls at either scale, half of them with background clutter. Training gives the networks opportunities to encounter the ambiguity. They receive no scale labels, privileged positions or instructions about which way to look. All weights remain fixed during testing.

## Can the choice break the tie?

Each clear pair has exactly the same four images, action values and chosen position before sampling. The smaller surface touches in time. The larger one arrives late. **Rank** counts the fraction of pairs where the smaller surface receives a strictly higher contact probability. A tie earns zero. This measure asks about order, so a small difference can count even if both predictions are below 50%.

| Training and test | Shifted | Views differ | Ranked higher | Tied | Ranked higher with a random shift |
|---|---:|---:|---:|---:|---:|
| Ordinary, clear | 39.0% | 21.5% | 19.8% | 78.5% | 56.5% |
| With close calls, clear | 100% | 96.6% | 96.3% | 3.4% | 69.9% |
| With close calls, clutter | 94.6% | 88.2% | 85.7% | 10.4% | 69.0% |
| With close calls, earlier fixed geometry | 100% | 88.5% | 88.5% | 11.5% | 63.3% |

On 4,096 clear pairs the improvement over uniformly random displacement was **26.44 percentage points** [26.16, 26.68] for the eye trained with close calls. The mean gap in its two probabilities was .482. Clutter can reveal the scale even at the center through occlusion, so those 4,096 pairs test a different problem. The last row uses 2,048 pairs at the geometry that defeated the [original eye](looming.md).

## Was the extra view worth its price?

Score each decision by binary log loss plus .03 for moving. Lower is better. The main test weights ordinary scenes by two thirds and each kind of close call by one sixth. A random shift averages all eight alternatives. Permuting choices gives an unrelated scene’s action at the same total expense. Randomizing only the direction preserves the decision about whether to move on each scene.

| Decision | Trained with close calls | Ordinary training |
|---|---:|---:|
| Stay at the center | .4777 | .6094 |
| Always shift randomly | .4291 | .6023 |
| Permute actions between scenes | .4254 | .6037 |
| Randomize direction only | .4231 | .6069 |
| **Use learned choice** | **.3678** | **.6059** |
| Use that image and reverse reported displacement | .4834 | .6123 |

With close calls in training, choosing the view saved .1099 [.1045, .1156] against staying and .0613 [.0586, .0640] against always shifting randomly. Choosing direction alone saved .0554 [.0525, .0583]. All eight fits improved on each comparison. Reversing the displacement signal impaired prediction even though the images stayed fixed. On clear pairs that intervention still ranked 95.4% correctly, but it pushed priced loss from .392 to .723. The order of two probabilities can hide a large change in their quality.

## Which training helps in ordinary scenes?

The 8,192 ordinary scenes contain many cases where shifting is expensive relative to the information it provides. In the table, the forecast is the mean predicted probability and contact is its observed frequency. Brier score is the mean squared probability error.

| Test | Training | Shifted | Forecast | Contact | Brier | Loss | With price |
|---|---|---:|---:|---:|---:|---:|---:|
| Ordinary | Ordinary | 19.5% | .201 | .196 | .0798 | .2682 | .2741 |
| Ordinary | With close calls | 66.9% | .228 | .196 | .0808 | .2735 | .2936 |
| Mixture | Ordinary | 25.0% | .197 | .297 | .1788 | .5984 | .6059 |
| Mixture | With close calls | 77.1% | .301 | .297 | .1050 | .3446 | .3678 |

Both eyes saved something against their own center on ordinary scenes. The eye trained on those scenes alone had a .0195 [.0171, .0214] advantage over the other eye after costs. With close calls in the test mixture the advantage switched by a large margin. Which examples an organism encounters during training affects both its interpretation and its willingness to measure.

## Changing the price after training

| Price | With close calls, shifted | Priced loss | Stay | Always shift randomly | Ordinary training, shifted | Priced loss |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 95.0% | .3430 | .4777 | .3991 | 93.1% | .5761 |
| .01 | 88.9% | .3521 | .4777 | .4091 | 57.6% | .5911 |
| .03 | 77.1% | .3678 | .4777 | .4291 | 25.0% | .6059 |
| .06 | 62.1% | .3867 | .4777 | .4591 | 0.5% | .6093 |
| .12 | 43.8% | .4139 | .4777 | .5191 | 0.0% | .6094 |

These are the same mixture and models throughout. Both fixed options in this table use the eye trained with close calls. The price threshold is programmed. The network estimates the expected improvement before paying. A decline in movement when the price rises follows from this rule. The informative result is how much loss the chosen views save on new examples.

This experiment measures learned active sensing with an explicit prediction objective. The scene generator supplies a specific ambiguity, the extra measurement is instantaneous and the body pays in prediction units. Whether movement to learn about the world will emerge under energy and injury costs alone remains open.

## Reproduce

The descriptive 95% intervals use 32,768 paired resamples of the eight training seeds. Each seed sees the same test worlds. Intervals measure sensitivity to model fitting. The [design](aperture-design.md) gives all settings and exploratory checks. The [frozen networks](../results/aperture/policies/) and [summary](../results/aperture/evaluation/summary.json) include both training distributions.

```bash
python -m examples.viewpoint
python -m alife.experiments.aperture --out results/aperture/policies --audit
python -m alife.experiments.evaluate_aperture --root results/aperture/policies --out results/aperture/evaluation --audit
python -m tools.plot_aperture
python -m tools.export_aperture
node --test tests/aperture.test.cjs
```

The first audit reads the trained parameters. The second recomputes the decisions, interventions and summary on CPU. For a fresh fit, run `python -m alife.experiments.aperture` followed by `python -m alife.experiments.evaluate_aperture`. Both write under `runs/`. The [browser comparison](../tests/aperture.test.cjs) checks both networks against [Python fixtures](../tools/export_aperture.py) at all nine positions.

---

**Related experiment** · [Is one injury enough to learn to dodge?](escape.md)
