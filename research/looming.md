# Can a body foresee contact from images alone?

[Artificial Life](../README.md) · [Study 51 in the research log](README.md#51--is-that-shape-coming-toward-me) · [Glossary of senses](../GLOSSARY.md#senses)

> Stand still and look at a shape. Is it approaching, retreating or about to pass? This eye measures light in a ring around the creature. We know the true paths and can compare scenes with exactly the same final view.

**Four panoramic images reduced binary log loss by 37% relative to one image.** When the final image was identical, the history model ranked an approaching surface above a retreating one in 94.4% of comparisons. It ranked approach above a near miss in 81.2%. The body stayed still. This study established a sensory prediction. How to respond to it remains a separate question.

[**Change the trajectory in your browser**](https://26medias.github.io/artificial-life/vision.html) · [Design and pilots](looming-design.md) · [Trained networks](../results/looming/policies/) · [Measurements](../results/looming/evaluation/)

![Contact loss, forecasts on matched scenes and calibration by sensor geometry](../results/looming/evaluation/looming.png)

## What the organism could know

An [earlier body](motion.md) had direct access to surface velocity. This body has 64 evenly spaced receptors in a ring. Each reports six optical measurements at the nearest visible surface, or zeros for empty space. Five independent moving surfaces can overlap and hide one another. The network gets the readings and their magnitude. It has no channel for distance, velocity, size, identity or contact status.

The experience that teaches the eye comes later. The first touch in the next five ticks stimulates one of 64 skin ports and supplies a six-channel tactile signature. No touch is a possible outcome. A shared circular encoder learns to forecast those future measurements and reconstruct its sensory input. All training takes place across many short clips. No weights change while a test scene unfolds. There is no reward, concept of harm, motor action or inheritance in this experiment.

Eight matched pairs started with the same weights within each pair. During training and testing one eye received four consecutive panoramas and the other received four copies of the last panorama. Both saw the same physical scenes. Each trained for 2,000 updates with 128 new clips per update. We kept the final weights. The [protocol](looming-design.md) specifies the architecture, pilots, separate evaluation seeds and two primary comparisons.

## Does seeing motion help?

We used the same 8,192 fresh scenes for every fit. Contact occurred in 1,593 of them. Both models predicted the average frequency fairly well. The history model assigned much more probability to the scenes that actually ended in contact.

| Mean over eight fits | Four images | Last image |
|---|---:|---:|
| Binary log loss, lower is better | .2827 | .4485 |
| Joint loss for time, port or silence | 1.049 | 1.360 |
| Brier score | .0845 | .1432 |
| Forecast over all scenes | 19.37% | 19.87% |
| Forecast when contact happened | 54.97% | 27.22% |
| Forecast when contact never happened | 10.78% | 18.09% |
| Direction error on contact | 21.8° | 44.0° |
| Timing error on contact | .774 ticks | .876 ticks |
| Squared tactile signature error on contact | .257 | .504 |

The paired loss reduction was .1658 with a descriptive 95% interval of [.1640, .1673]. For actual contacts we scored the distance to the most probable skin port around the circle, the absolute error of the conditional expected tick, and the squared distance to the actual signature. We scored every hit even if the model assigned it low probability.

Order mattered. Reversing only the first three images raised history loss to .3389. Repeating the last image at test time raised it to .4835, worse than training the snapshot model on that same input. The controls change the distribution seen by a frozen network.

## Hold the last image still

Each of 4,096 triples had a shared present scene. Change a single surface's trajectory so it either touches in 3.25 to 4.85 ticks, heads away, or passes with .045 clearance. Other surfaces could obstruct the view and would never touch. We repeated the comparison without them. The code verifies identical final images, actual contact outcomes, and identical predictions when the model input is the same.

| Probability of touch | Approach | Retreat | Near miss |
|---|---:|---:|---:|
| History with other surfaces | 36.04% | 8.57% | 23.43% |
| Snapshot with other surfaces | 19.53% | 19.53% | 19.53% |
| History in isolation | 37.21% | 0.81% | 18.65% |
| Snapshot in isolation | 7.38% | 7.38% | 7.38% |

With other surfaces, the mean gap between approach and retreat was 27.47 percentage points [26.90, 28.01]. The approach advantage over a near miss was 12.61 points [12.23, 13.01]. In isolation the corresponding strict rankings succeeded in 99.99% and 89.56% of comparisons. Ties count as failures. A higher ranking can still mean low confidence. Every constructed approach touched, yet the model on average gave it only about one chance in three. These deliberately selected trajectories differ from the training distribution.

## When more receptors or a different body change the answer

We changed one physical property at a time without retraining the eye. The same seeds generate the scenes. Widening the skin also changes which surfaces could have touched before the last frame. As in training, those surfaces are omitted.

| Test | Actual hit rate | History forecast | History loss | Snapshot loss |
|---|---:|---:|---:|---:|
| Original geometry | 19.45% | 19.37% | .2827 | .4485 |
| 96 rays instead of 64 | 19.45% | 24.16% | .2862 | .4745 |
| Radius .125 instead of .085 | 25.22% | 19.24% | .3588 | .5149 |

The temporal advantage survived both changes, with paired reductions of .1883 [.1830, .1936] and .1560 [.1534, .1589]. Calibration shifted. A wider skin produces more contact than the training body would expect. Increasing the density of rays changes the number of pixels covered by a given surface. For the original eye, predictions in the 60–70% bin averaged 65.0% and contact occurred 69.4% of the time. In the 90–100% bin those figures were 94.6% and 96.4%. The plot pools counts across fits for each bin. Reusing a scene does not make it another independent scene.

### Two worlds the eye cannot tell apart

Scale the radius, distance and speed of a single approaching surface by two. Leave the observer unchanged. In 1,024 matched pairs **every pixel of every image was identical**. One surface touched at 4.75 ticks, the other at 5.28125. Only the first lay inside the forecast horizon. Both received exactly the same predictions, 12.09% on average with history and 2.87% with the snapshot. A measurement from another position could break this ambiguity.

The [browser experiment](https://26medias.github.io/artificial-life/vision.html) runs the first pair of trained encoders and contact heads locally. The initial angle of 42° illustrates expansion visible to the eye. Set it to 0° and a straight approach can appear unchanged between frames because an edge falls between rays. The scale buttons show the second, geometric limit. The browser examples illustrate the mechanism. All estimates above use the prespecified test sets.

## All training pairs

| Seed | History loss | Snapshot loss | Approach minus retreat | Approach minus miss |
|---|---:|---:|---:|---:|
| 159011 | .2856 | .4479 | .2833 | .1326 |
| 159017 | .2810 | .4484 | .2657 | .1167 |
| 159029 | .2838 | .4489 | .2862 | .1283 |
| 159037 | .2806 | .4484 | .2771 | .1356 |
| 159049 | .2803 | .4484 | .2737 | .1258 |
| 159061 | .2832 | .4488 | .2601 | .1235 |
| 159071 | .2860 | .4476 | .2777 | .1255 |
| 159079 | .2813 | .4494 | .2739 | .1211 |

Both differences use the triples with other surfaces. Intervals use 32,768 paired bootstrap resamples of the eight training pairs, seed 159151. These intervals describe variation across fits conditional on the selected scenes, body, training distribution and network. They do not estimate uncertainty across possible ecologies.

## Reproduce

Use the [project environment](../README.md#reproduce). The training and evaluation commands use two CPU threads. To fit and measure from scratch run

```bash
python -m alife.experiments.looming --out runs/looming
python -m alife.experiments.evaluate_looming --root runs/looming --out runs/looming-eval
python -m tools.plot_looming --root runs/looming-eval
```

To check the supplied weights and recompute the published measurements run

```bash
python -m alife.experiments.looming --out results/looming/policies --audit
python -m alife.experiments.evaluate_looming --root results/looming/policies --out results/looming/evaluation --audit
python -m unittest tests.test_looming
node --test tests/eye.test.cjs
```

The [exporter](../tools/export_looming.py) also writes 15 independent examples. The Node test checks ray occlusion, the address of first touch and every probability for both models against PyTorch. The forecast comparison allows absolute differences below .00001. The [physical model](../alife/habitats/optics.py), [encoder](../alife/neural/looming.py), [trainer](../alife/experiments/looming.py) and [evaluation](../alife/experiments/evaluate_looming.py) are separate.

---

**Related experiment** · [Can an eye learn where to take a second look?](aperture.md)
