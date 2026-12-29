# A dodge that works head-on can fail from the side

[Artificial Life](../README.md) · [Study 57 in the research log](README.md#57--can-a-good-dodge-put-an-animal-in-harms-way) · [Glossary of experiments](../GLOSSARY.md#experiments)

> A dodge that works against a direct hit might steer an animal into the path of something that would have missed. We use the same familiar object and shift the line of approach a little to the left or right.

Two controllers had avoided every direct return after injury. When we moved the path just outside the body, **one controller steered into 503 of 512 passes on one side and none on the other**. The second hit all 512 on the opposite side. In all these trials a body that stayed still would have been safe.

We chose those two controllers because of their [earlier results](escape.md#when-escape-fails). The other six four-image controllers had **zero injuries in 6,144 such passes**. This difference is a reason to inspect individual policies before drawing conclusions from an average.

[Inspect 161037](https://26medias.github.io/artificial-life/inspect.html?record=passing-161037.json) · [Inspect 161061](https://26medias.github.io/artificial-life/inspect.html?record=passing-161061.json) · [Design and selection](passing-design.md) · [Observations](../results/passing/)

![First response and later contact for the two selected controllers, and the effects of replacing earlier images for the other six](../results/passing/passing.png)

## Identify the side before measuring the failure

The body first experienced one injury. We used 512 direct approaches at new angles to estimate its average sideways movement. Positive means counterclockwise from the bearing to the surface. A value of 1 means a full step sideways. We measured the expectation over all nine motor commands at the first free decision. The sign predicted which side would pose a problem.

We then used 512 fresh cases. Each had two paths that passed equally far from the stationary center, one on each side. The surface approached at .12 units per tick. The closest distance was .245, leaving a gap of .045. We checked that the two paths and a direct approach gave exactly the same image across all six bands of all 64 rays at the first choice. Earlier images could distinguish them.

| Four-image actor | Sideways calibration | Direct hit | Hit on predicted side | Hit on opposite side | Change in first turn |
|---|---:|---:|---:|---:|---:|
| 161011 | −.018 | 33.4% | 0 | 0 | −.085 |
| 161017 | +.008 | 34.8% | 0 | 0 | −.126 |
| 161029 | −.021 | 1.2% | 0 | 0 | −.608 |
| 161037, selected | +.805 | 0% | 503 | 0 | −.105 |
| 161049 | +.108 | 3.1% | 0 | 0 | −.402 |
| 161061, selected | −.794 | 0% | 512 | 0 | −.029 |
| 161071 | +.022 | 3.1% | 0 | 0 | −.530 |
| 161079 | −.037 | 32.4% | 0 | 0 | −.138 |

The last column measures the first command toward the predicted side when the surface passes there, minus the same component on a reflected pass. A negative difference is a correction away from the passing side. Even the two selected actors corrected a little, but their strong preference remained. Both replays show the matched view at tick 17 and the second injury at tick 23.

Averaging over both sides of all eight controllers gives 12.4% injuries [0.0, 30.8]. The predicted side exceeds its mirror by 24.8 percentage points [0.0, 61.6]. Both estimates and their resampling intervals are zero across the six other controllers at this distance. They contribute no evidence of a general injury bias toward the calibrated side. Their average first correction was −.315 steps [−.482, −.160]. For the six corresponding single-image actors it was approximately zero.

## Feed the eye a misleading path

We reflected the three earlier images while keeping the current image and physical future unchanged. This creates an abrupt change in direction. In another trial we left those three images empty. We also tested the original preview while muting the two private association pathways. Each measurement averages both sides at .245.

| Intervention | Injury after harm, all eight | Injury after harm, other six | Contact after gain, other six | Turn change, other six |
|---|---:|---:|---:|---:|
| Actual preview | 12.39% | 0.00% | 99.97% | −.315 |
| Opposite preview | 15.84% | 4.49% | 99.95% | +.315 |
| Blank preview | 12.41% | .08% | 99.98% | .000 |
| Associations muted | 44.51% | 51.71% | 49.01% | +.012 |

In the six other controllers the opposite preview added 4.49 injury points [.47, 9.57]. Three of the six accounted for the increase. Reversing the preview swaps the two pre-decision histories exactly, so the sign reversal in the first command is a check on the intervention. The later injuries show that some bodies failed to recover in time. The single-image actors with working memory avoided all .245 passes after injury with actual, blank and reversed previews at this speed. They also suffered many more direct impacts.

## Change the geometry

| Speed | Direct hit, four images | Direct hit, single | Hit on .245 pass, four | Hit on .245 pass, single | Hit on .245 pass, other six with four |
|---|---:|---:|---:|---:|---:|
| .075 | .10% | .02% | 9.70% | 0% | .05% |
| .120 | 13.50% | 77.29% | 12.39% | 0% | 0% |
| .180 | 55.44% | 99.24% | 11.95% | .01% | .02% |

The initial distance changes with speed to preserve four ticks until a direct impact at rest. At .12 the other six four-image actors took hits in 5.94%, 1.73% and .49% of passes at .08, .14 and .18 respectively, all of which would hit a resting body. At .22 the collision rate was .07%. At .245, .26 and .32 it was zero. The [complete curves](../results/passing/summary.json) include both signs at each distance.

These are chosen paths with equal weighting. They do not measure how often an accident happens in a free population. The opposite habits belong to different training runs. Whether private experience alone can create such persistent differences under a common inherited policy is open.

## Reproduce

The [code](../alife/experiments/passing.py) reads the [same frozen controllers](../results/escape/policies/). No new training is needed. The intervals are descriptive percentiles over 32,768 paired draws of fitted controllers. The six-controller check still shares the earlier training and some earlier observations informed this study.

```bash
python -m alife.experiments.passing --out results/passing --audit
python -m tools.plot_passing
python -m examples.record_passing
python -m alife.experiments.passing --device cuda --resume
```

The last command writes a new experiment under `runs/passing`. We independently ran both eyes for seeds 161029 and 161049 on CPU. All 360,448 branch records agreed with CUDA on the tick of contact or its absence. Stored initial motor measurements differed by at most .00001. Run that check on a separate output directory with `--device cpu --seeds 161029 161049`.

---

**Related experiment** · [Which memory tells a creature to dodge?](recall.md)
