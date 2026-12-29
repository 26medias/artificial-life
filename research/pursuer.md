# Moving away can shorten a life

[Artificial Life](../README.md) · [Study 25 in the research log](README.md#25--does-withdrawing-after-injury-keep-an-organism-alive) · [Glossary of learning](../GLOSSARY.md#learning)

> A thrown object keeps going when you dodge. A hunter can turn and try again. Here the animal learns from a first injury, and we can measure both its first reaction and the time until it gets caught.

A trained organism lost energy on first contact. It tended to move away when it sensed the injury. At a pursuer speed of .085, that report bought the organism an average of **13.7 more ticks of life** than a false report of gain. At .125 it cost **30.8 ticks**. All five material-trained controllers and all five speed-trained controllers showed this reversal.

[Watch the medium pursuit](https://26medias.github.io/artificial-life/inspect.html?record=pursuit-medium-503.json) · [Watch a fast pursuit](https://26medias.github.io/artificial-life/inspect.html?record=pursuit-fast-521.json) · [See a counterexample](https://26medias.github.io/artificial-life/inspect.html?record=pursuit-fast-601.json)

These links show individual inspection worlds. In the third, the body on the left survives despite the population average going the other way. The inspector includes both speeds for every fit. Start at **First contact**, then step through **Feedback** and **Pump ready**. Body 0 uses the learned controller. Body 1 uses a programmed pursuit rule.

![Movements after injury and two measures of survival for ten trained controllers](../results/pursuer/pursuit.png)

[Design and predictions](pursuer-design.md) · [Energy exchange](../alife/spatial/exchange.py) · [Paired test worlds](../results/pursuer/summary.json) · [Movement playback](../results/pursuer/replay/summary.json)

## The same injury, three reports

The original [material](approach.md) and [speed](motion.md) controllers learned to move around independently traveling surfaces. Those surfaces disappeared on contact. Here another body stays in the world. It steers toward the first angular moment of its optical image, up to a limit on its turn per tick. It can withdraw one unit of energy from a body it touches, then has to wait twelve ticks. Both bodies sense a local optical panorama. Neither receives the other body's coordinates. The trained controller does not use the additional stock and scent receptors of this world.

The smaller body starts with 3.5 units of energy, moves .065 per tick at a cost of .004 and dies at zero. Both bodies can pass through each other. We test contact along each step. The smaller body must rest through an initial collision at tick 6. It loses a real unit of energy in every condition. At tick 7 it receives an accurate report, no effect reading, or reversed readings that indicate a gain. The tactile signature is preserved. It can move freely from that decision on. Both bodies react to the resulting world. All later reports are accurate.

The experiment tests transfer without further reinforcement training. Personal associations, internal state and private weights can change. The pursuer has no learning mechanism. We paired 512 new initial bearings and appearances across all fits and reports. The preselected main comparison limits turning to .5 radians per tick. A life can last another 89 ticks after the first injury.

## Approach, delay and survival disagree

Values below are equal-weight means over five fits per training family. Radial movement is averaged during the first twelve ticks after injury. Positive values mean propulsion toward the pursuer. The next withdrawal is its absolute tick, using 96 if it never happened.

| Training | Speed | Report | Radial movement | Next withdrawal | Ticks alive | Alive at 96 |
|---|---:|---|---:|---:|---:|---:|
| Material | .085 | Injury | −.0479 | 25.52 | 59.16 | .000 |
| Material | .085 | Silent | +.0139 | 21.80 | 51.42 | .0004 |
| Material | .085 | Gain | +.0583 | 19.44 | 45.47 | .000 |
| Material | .125 | Injury | −.0425 | 22.12 | 49.48 | .000 |
| Material | .125 | Silent | +.0170 | 31.20 | 55.37 | .113 |
| Material | .125 | Gain | +.0584 | 76.42 | 80.31 | .723 |
| Speed | .085 | Injury | −.0480 | 25.36 | 59.27 | .000 |
| Speed | .085 | Silent | +.0208 | 19.69 | 48.55 | .000 |
| Speed | .085 | Gain | +.0578 | 19.41 | 42.80 | .000 |
| Speed | .125 | Injury | −.0310 | 24.81 | 55.81 | .150 |
| Speed | .125 | Silent | +.0302 | 42.33 | 64.83 | .364 |
| Speed | .125 | Gain | +.0576 | 77.32 | 81.52 | .759 |

At .085, moving away generally delayed death. Almost no one survived to the end. Compared with silence, reporting the injury gained 7.73 [5.88, 9.95] ticks in the material family and 10.72 [10.05, 11.29] in the speed family. At .125 the corresponding effects were −5.89 [−10.73, −1.01] and −9.02 [−16.64, −.23]. They varied considerably by fit.

### The main comparison by training seed

All differences are accurate report minus report of gain. The interaction is the duration difference at .085 minus that at .125. The intervals use 32,768 paired resamples of training seeds within each family. They describe variation across five fits on shared test worlds.

| Fit | Movement .085 | Movement .125 | Ticks .085 | Ticks .125 | Interaction |
|---|---:|---:|---:|---:|---:|
| 503 | −.1095 | −.1036 | +14.81 | −30.06 | 44.87 |
| 509 | −.1043 | −.0993 | +13.19 | −31.85 | 45.04 |
| 521 | −.1009 | −.0965 | +12.16 | −30.75 | 42.90 |
| 523 | −.1095 | −.1057 | +14.05 | −29.97 | 44.02 |
| 541 | −.1066 | −.0997 | +14.23 | −31.54 | 45.77 |
| Material mean | −.1062 | −.1010 | +13.69 | −30.84 | 44.52 |
| 95% interval | [−.1090, −.1033] | [−.1040, −.0983] | [12.78, 14.42] | [−31.51, −30.16] | [43.58, 45.30] |
| 601 | −.1034 | −.0749 | +18.74 | −3.77 | 22.51 |
| 607 | −.1041 | −.0838 | +17.56 | −23.95 | 41.51 |
| 613 | −.1100 | −.1046 | +15.30 | −36.71 | 52.01 |
| 617 | −.1049 | −.0858 | +16.68 | −29.16 | 45.84 |
| 619 | −.1065 | −.0942 | +14.06 | −34.94 | 49.00 |
| Speed mean | −.1058 | −.0886 | +16.47 | −25.71 | 42.18 |
| 95% interval | [−.1080, −.1040] | [−.0983, −.0805] | [15.01, 17.86] | [−34.49, −14.40] | [32.21, 49.57] |

The geometry matters. With no turning, both bodies continued long enough for every focal organism to live all 89 ticks. With a turn allowance of one radian, most died near the earliest possible time of 39 ticks. At .30 radians, the accurate-minus-gain differences at .085 and .125 were just +2.02 and −.73 ticks for the material family. Even against a slower pursuer at .055 with .5 turning, the accurate report gave shorter lives by 7.37 ticks. A favorable straight-line speed ratio alone did not ensure escape.

## Replay a movement while retaining a different memory

This exploratory follow-up used 512 fresh worlds per case. It was specified after the excluded pilots and first two material fits suggested the reversal. At each speed, record what the observer actually did during the twelve ticks before the pump was ready. Cross those movements with both reports. During playback the focal body's commands are forced, both brains still process their observations and the pursuer keeps responding. With the same commands, both bodies' physical state matched exactly through the start of tick 19. The replay of each original path under its own report also reproduced its subsequent outcomes.

![Playback in four combinations at each speed and sensitivity to the time until the next withdrawal](../results/pursuer/playback.png)

The four central columns give mean ticks alive for the four combinations of the **source of the path / report to the brain**. I means injury and G means gain. The movement effect is the difference between the two paths, averaged over reports. The retained effect is the difference between reports, averaged over paths. Together they give the ordinary difference I/I minus G/G.

| Training | Speed | I/I | I/G | G/I | G/G | Movement | Retained | Total |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Material | .085 | 59.36 | 48.80 | 50.63 | 45.86 | +5.83 | +7.67 | +13.50 |
| Material | .125 | 49.56 | 46.29 | 54.19 | 80.68 | −19.51 | −11.61 | −31.11 |
| Speed | .085 | 59.26 | 44.07 | 49.95 | 42.85 | +5.26 | +11.15 | +16.41 |
| Speed | .125 | 56.10 | 52.31 | 57.96 | 81.60 | −15.57 | −9.92 | −25.49 |

These effects interact. With material training at .125, reporting injury helped slightly on the injury path and was very costly on the gain path. The difference between those two effects was 29.76 ticks [28.97, 30.97]. The corresponding interaction with speed training was 27.43 ticks [22.88, 31.73]. At .085 these interactions were 5.79 and 8.09. The split above is an average over interventions. It cannot assign a fixed fraction of survival to one mental process.

### Distance alone was misleading

Just before another withdrawal became possible at .125, the material-trained organisms on the injury path were farther away on average (.494 versus .257). But the pursuer's heading was now directed **toward** them, with mean projection +.738 versus −.587. On the ordinary injury path, 3.9% lost energy immediately at tick 19 and 96.1% lost it later. On the ordinary gain path, 6.9% lost energy immediately and 31.4% lost it later. These are mutually exclusive categories for the first further withdrawal. At .085, 82.0% on the gain path lost energy as soon as the pump was ready, compared with 5.2% on the injury path.

The faster pursuer can pass its target. The timing of turning, passing and repeated extraction offers a plausible physical explanation. Changing the recovery period from 12 ticks to 6, 18 or 24 changed the material family's .085 advantage from +13.50 to +.99, −.44 and +1.22 ticks. At .125 the −31.11 effect became −28.69, −21.66 and +.04. At long recovery periods the fixed horizon limits how many fatal withdrawals are possible.

The focal controller learned under a different contact law. It had no training incentive to manipulate a pursuer's turn. This experiment demonstrates the cost of transferring a response into a closed interaction. It leaves open whether a learner in that interaction could discover an effective maneuver on its own.

## Reproduce

```bash
python -m alife.experiments.evaluate_pursuer --out results/pursuer --audit
python -m alife.experiments.replay_pursuit --out results/pursuer/replay --audit
python -m alife.experiments.evaluate_pursuer --resume
python -m alife.experiments.replay_pursuit --device cuda --resume
python -m examples.record_pursuit --out runs/recordings
python -m pip install -r requirements-figures.txt
python -m tools.plot_pursuer
```

The first two commands recompute the statistics from the archived observations, check energy balances and validate the movement records. The next two rerun the primary experiment on CPU and the playback on CUDA from the [material](../results/navigation/policies/) and [speed](../results/motion/policies/) weights. The playback also runs on CPU. The browser recordings use one independent CPU seed, 114163, for every fit and both speeds.

---

**Related experiment** · [Can a good dodge put an animal in harm’s way?](passing.md)
