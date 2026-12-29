# Can a moving body learn the link between its own senses?

[Artificial Life](../README.md) · [Study 61 in the research log](README.md#61--can-a-moving-animal-teach-itself-to-recognize-smells) · [Glossary of learning](../GLOSSARY.md#learning)

> The animal has one short day to learn which sights go with which smells. It can move, so it chooses some of the examples it learns from. We can copy it at dusk and switch off just the connections it formed that day.

**Yes. The first 48 ticks of movement supplied enough evidence to help in darkness.** Each body started with 54 zero synapses connecting smell to sight. Keeping the weights it acquired during the day added **.105 net units per life** after dark. Every follow-up motor benefited. Increasing the learning rate fivefold hurt every one of them.

[Try the short example](../examples/branch_senses.py) · [Protocol and pilot](twilight-design.md) · [Controller](../alife/neural/twilight.py) · [Experiment](../alife/experiments/twilight.py) · [Counts and estimates](../results/twilight/)

![Net during movement, recall in new scenes and the difference between keeping and removing the private map](../results/twilight/twilight.png)

## What did the moving body have to learn?

The [previous moving body](nocturnal.md) came with two trained sensory encoders. We removed both. Each new individual has the same kinds of optical and chemical receptors, with a different random ordering of its chemical channels. It retains the trained recurrent motor and regulator. During the day it steers by sight. Between decisions a [private learning rule](rewiring.md) uses simultaneous sights and smells to predict the six visual measurements from the nine chemical measurements. No motor reward or contact effect enters this update.

The motor can still recall contact outcomes. A contact stores the **measured** pattern from the preceding decision with its effect. At night a smell can query old odor records directly. To compare it with a visual record the body must predict the visual pattern.

The world contains four materials per life. Attention to a single source is never supplied. Every tick the body averages a four-frame history of the full local arrays. Mixing, occlusion and lingering odor all affect what it learns.

## Same life, different memory

At nightfall we branched each life. All branches start in the same place with the same body, scene, past decisions and contact history. Only the specified intervention changes. Every active movement costs .016 units. A gain is worth one and an injury costs one.

| Intervention before 48 dark ticks | Gains | Injuries | Movements | Net | Own minus this arm, 95% interval |
|---|---:|---:|---:|---:|---:|
| Keep the body's map | 1.487 | .957 | 27.16 | +.096 | — |
| Zero the map | 1.523 | 1.281 | 15.77 | −.010 | +.105 [.089, .120] |
| Shift the odor history by 24 ticks | 1.377 | 1.053 | 27.00 | −.108 | +.204 [.192, .217] |
| Reconnect the map at random | 1.467 | 1.156 | 21.62 | −.035 | +.131 [.119, .143] |
| Substitute a donor map with matched wiring | 1.545 | 1.225 | 18.24 | +.029 | +.067 [.058, .076] |
| Clear contact records once | 1.523 | 1.281 | 15.76 | −.010 | +.105 [.088, .121] |

Using the acquired link prevented .324 injuries while costing .036 gains and 11.39 additional movements. The first 12 ticks accounted for .052 of the .105 net benefit. The last 12 accounted for .013.

Timing mattered even when the amount of movement barely changed. Rebuilding the map from sights and smells half a day apart reduced gains by .110 and added .096 injuries. Both normal and shifted histories provided 45.03 usable pairs on average. The same four materials could recur at either time. The shifted control can therefore retain some genuine correspondence.

## Does the map work outside the original world?

We took the map alone, with the same receptor wiring, to a stationary [test with entirely new materials](calibration-design.md#a-test-that-cannot-teach-the-association). The test supplied two new visual contacts and two new odor probes. All earlier episodic records and movement history were absent.

| Map | Correct sign | Mean recalled effect times true sign |
|---|---:|---:|
| Own | 58.65% | .0362 |
| Donor, matched wiring | 58.50% | .0348 |
| Shifted history | 52.39% | .0090 |
| Reconnected at random | 49.93% | −.0006 |
| Zero | 50.00% | .0000 |

The body's own map beat the matched donor by only .15 percentage points in the new world (−.31 to +.62). In its original world the same body earned .067 more with its own map. A donor lived through different materials, trajectories and contacts. This comparison leaves open which differences account for the advantage. Matching a donor's wiring requires observer knowledge.

A [follow-up with new lives](donors.md) replayed both daylight paths with both sets of materials. Keeping the same materials helped. Keeping the exact movements added little compared with a day spent resting while surfaces approached.

## Limits and failures

| Change | Own net | Zero net | Difference | 95% interval |
|---|---:|---:|---:|---:|
| Keep only the last release | +.464 | +.219 | +.245 | +.234 to +.261 |
| Standard | +.096 | −.010 | +.105 | +.089 to +.120 |
| Use only the current frame | +.135 | +.054 | +.081 | +.072 to +.089 |
| Smaller body and fewer receptors | +.034 | −.019 | +.052 | +.039 to +.063 |
| Increase the rate from .1 to .5 | −.064 | −.010 | −.054 | −.069 to −.042 |
| All surfaces drift | −.116 | −.045 | −.072 | −.078 to −.065 |
| Reverse every effect at nightfall | −.623 | +.027 | −.649 | −.675 to −.624 |

The faster rule prevented .256 injuries relative to no map, but lost .130 gains and spent .181 more on movement. The [stationary test](rewiring.md) found a benefit for that same rate soon after a wiring change. Here the wiring stayed constant within each life. The body repeatedly sampled a small number of materials while moving. These are different pressures on memory.

Shortening the trail improved both arms. It changed the intensity and age of the signal and the number of usable pairs (42.09 for simultaneous and 41.31 for shifted). Removing the need for a trained sensory encoder still leaves substantial structure supplied by the experimenter, including averaging, a fixed emission law, memory organization and the motor's prior training. Net return does not measure reproductive fitness.

## Every motor

Each row uses 2,048 matched lives. The first motor was also used for a pilot. Estimates above average the seven other motors. Intervals use 32,768 resamples of these seven fits, paired across conditions. They are descriptive, pointwise intervals.

| Motor | Own | Zero | Shifted | New material test |
|---|---:|---:|---:|---:|
| 167011, pilot motor | +.163 | +.053 | −.053 | 58.35% |
| 167017 | +.140 | +.034 | −.065 | 59.20% |
| 167029 | +.084 | −.041 | −.116 | 58.47% |
| 167037 | +.041 | −.062 | −.176 | 58.91% |
| 167049 | +.053 | −.039 | −.126 | 58.03% |
| 167061 | +.137 | +.002 | −.063 | 58.64% |
| 167071 | +.033 | −.031 | −.156 | 58.47% |
| 167079 | +.183 | +.069 | −.054 | 58.79% |

## Reproduce

Use the [CPU setup](../README.md#reproduce). The audit checks the motor sources, counts and paired estimates. The example runs a small independent sample and demonstrates the [branching interface](../FRAMEWORK.md#branch-a-moving-life-at-a-decision).

```bash
python -m examples.branch_senses
python -m unittest tests.test_twilight tests.test_twilight_branches
python -m alife.experiments.twilight --out results/twilight --audit
python -m tools.plot_twilight
```

A second run on the original CUDA setup matched every archived action digest, contact and movement count, usable-pair count and probe summary. To check the full archive on compatible hardware, or to generate a separate set of measurements, use the respective commands below.

```bash
python -m alife.experiments.twilight --device cuda --out results/twilight --reproduce
python -m alife.experiments.twilight --device cuda
```

---

**Related experiment** · [Does learning to connect sight and smell help a family survive?](daylight.md)
