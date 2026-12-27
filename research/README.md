# Research log

[Project mission](../MISSION.md) · [Framework guide](../FRAMEWORK.md)

This log tracks the evidence for each capability and the limits of that evidence. Previous studies remain available as task-specific baselines in [conditioning](../METHODS.md) and [reversal learning](../REVERSAL.md).

## 01 · Can the same lifecycle support unlike bodies and worlds?

**Test.** Run one designed local response on two distinct topologies and four body types. Keep the engine, observation boundary, controller, inheritance and identity rules fixed. The field version uses local directional probes. The graph version observes the same scalar quantity at adjacent sites. Both use a concurrent stock allocation rule. Each world starts with six individuals and has capacity for 16.

| Configuration | CPU mean alive | GPU mean alive | GPU total births | GPU total deaths |
|---|---:|---:|---:|---:|
| Rooted, 2D | 9.16 | 11.09 | 2,928 | 1,626 |
| Inertial, 2D | 16.00 | 16.00 | 4,096 | 1,536 |
| Turn-limited, 2D | 16.00 | 16.00 | 4,096 | 1,536 |
| Inertial, 3D | 16.00 | 16.00 | 4,096 | 1,536 |
| Network hopper | 15.91 | 15.87 | 4,062 | 1,502 |

The census is at tick 400. [CPU results](../results/transfer/cpu.json) use 32 worlds per configuration. [CUDA results](../results/transfer/cuda.json) use 256. The seeds are 1171 on both devices, but the random streams and sample sizes differ. This is a compatibility check. It does not rank strategies, hardware or organism fitness. Several groups saturate the population cap.

**What passed.** The same response ran without topology or species branches. Tests check energy balance, independence of parallel worlds, permutation of population order, newborn reset, sensor occlusion and shared stock allocation. A mixed population test runs anchored and mobile bodies together. A non-spatial test uses exchange between two populations and no coordinates.

**What was supplied.** The port response, metabolism, motion mechanics, mutation rule and growth process are specified by the experiment. No learning claim follows from this test. These tests establish an interface that can carry learned modules.

```bash
python -m examples.transfer --worlds 32 --steps 400
python -m examples.transfer --device cuda --worlds 256 --steps 400
```

## 02 · What survives sensory compression?

An encoder compresses each ray from 12 measurements to eight values. The mean squared error on synthetic test scenes was 0.00147, compared with 0.00462 for PCA. In crowded dim worlds, resource intake under a fixed response came within 0.7% of raw sensing even as the decoder missed 84.5% of close approaches. We varied material properties while exactly preserving trajectories, then tested unlabeled calibration across five training seeds. More varied experience helped transfer but did not make aggregate reconstruction accuracy a reliable proxy for preserving motion cues.

[Study, assumptions and reproduction commands](perception.md) · [Reference sensor](../alife/retina.py) · [Calibration results](../results/calibration.json)

## 03 · Can a private experience change a later choice?

In a contextual sampling task, the same material can have opposite effects across worlds and within a life. Five matched training seeds favor the modular policy over a recurrent baseline with the same experience and nearly identical trainable parameter count. The modular model has substantially more private memory. Blocking episodic recall drops its score from 0.591 to 0.401. Suppressing endocrine drive has very little effect in this task. Neither design preserves a strong preference through 64 unrelated contacts.

[Study and limitations](adaptation.md) · [Evaluation results](../results/adaptation/learning.json) · [Branch a life at a single contact](../examples/experience.py)
