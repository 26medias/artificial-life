# Can changing how long a memory lasts help a moving body recover?

[Artificial Life](../README.md) · [Study 48 in the research log](README.md#48--does-forgetting-still-help-when-the-animal-picks-its-own-meals) · [Glossary of learning](../GLOSSARY.md#learning)

> After a sudden change, an animal might need to taste an old favorite again to discover that it is harmful. In a moving body, a habit of avoiding some materials changes the evidence available to its memory.

[Design](relearning-design.md) · [Assembly and world changes](../alife/experiments/relearning.py) · [All paired estimates](../results/relearning/summary.json) · [Measurements](../results/relearning/)

Old evidence can be costly. After a change, an actor with gradual control of memory retention gained **1.59 more units** over the next 192 ticks than the same controller keeping all available evidence. All eight trained pairs improved. In an unchanged world every pair lost a little, averaging .070 units.

The best forecaster on a [fixed stream of encounters](revision.md) had used immediate neural updates. When allowed to move, that body had the fewest injuries of the three neural variants but also the fewest gains. A simple calibrated pair of constant retention rates earned the highest average return after a change.

![Net gain and forecast error over time, plus the distribution of returns by controller](../results/relearning/relearning.png)

## The body can choose what it encounters

We took the eight [adaptive actors](anticipation.md) and changed one part of each brain. The private store remembers up to eight tactile contacts and the outcomes they caused. It also maintains four scores of how useful different comparisons of sensory readings have been. Every time feedback arrives, a regulator can reduce the influence of older records and scale the scores. The actor remains free to use its plastic weights, recurrent state and other internal signals.

The [earlier memory experiment](revision.md) trained each regulator on supplied observations. In this test we froze all shared weights. A motor choice can change the next observation, including whether a visual impression ever leads to a tactile reading.

We tested 1,024 fresh worlds per fit. The body first moved freely for 192 ticks in a world where either the appearance or the speed of each surface predicted its effect. Each life then continued from the exact same state in three futures. The rule stayed the same, every outcome reversed or the other sensory property became predictive. Even the surfaces already in view could change. The first action after the split matched across futures. No switch flag or answer was observable.

## Return in the next 192 ticks

A gain adds one, an injury costs one and a movement costs .004. The table gives net return. The last column equally weights the four changes. Every life enters the average, including those without contact.

| Influence of old evidence | Material stays | Speed stays | Material reverses | Speed reverses | Material to speed | Speed to material | Changes |
|---|---:|---:|---:|---:|---:|---:|---:|
| Keep all within capacity | 5.896 | 6.873 | −.650 | .063 | 1.613 | .908 | .483 |
| Gradual | 5.801 | 6.829 | .960 | 1.617 | 3.631 | 2.078 | 2.072 |
| Immediate | 5.879 | 6.875 | 1.209 | 1.459 | 2.328 | 1.135 | 1.533 |
| One rate | 5.760 | 6.776 | .626 | 1.588 | 4.032 | 2.860 | 2.276 |
| Fixed pair | 5.011 | 6.687 | .808 | 1.663 | 4.155 | 2.661 | **2.322** |
| Surprise rule | 5.839 | 6.864 | 1.094 | 1.357 | 2.414 | 1.055 | 1.480 |

Gradual regulation used two controls and four accumulating internal signals. The immediate variant used new neural drives directly, retaining recurrent access to the previous drives. A third network used the same rate for both controls. The fixed pair kept half the older record weights and three quarters of the scores. A programmed surprise response cleared both when the observed outcome had received probability below .1. Both reference rules were selected on separate data before these movement trials.

**The advantage over keeping everything came almost entirely from avoiding injury.** The gradual version avoided 1.57 injuries while adding only .027 gains and 1.95 active movements. Its first 48 ticks after the change still cost .449 net units. In the next block it gained .486 while the persistent version lost .165.

| Changed worlds | Gains | Injuries | Active ticks | Forecast loss |
|---|---:|---:|---:|---:|
| Keep all | 4.965 | 3.757 | 181.1 | .758 |
| Gradual | 4.992 | 2.188 | 183.0 | .474 |
| Immediate | 4.075 | 1.803 | 184.8 | .491 |
| One rate | 5.519 | 2.516 | 181.8 | .490 |
| Fixed pair | 5.424 | 2.375 | 181.9 | .490 |
| Surprise rule | 3.996 | 1.775 | 185.1 | .513 |

The last column measures mean negative log probability of the correct outcome for 16 independently drawn surfaces from the same world. Every 48 ticks, we read the private memory on these common queries immediately before the last move. The answers never reached the body. This separates its accuracy on comparable questions from the reward it earned along its own path. Different actors may still have collected very different evidence. [Study 49](sampling.md) crosses the observed histories and the memories reading them.

## How consistent was the difference?

Each estimate compares gradual regulation with one alternative. Positive differences favor gradual regulation. Intervals use 32,768 paired resamples of the eight training indices, seed 156151. They describe variation across those fitted systems on these shared worlds. They do not account for every comparison in the table.

| Other retention | Changed, gradual minus other | Descriptive 95% interval | Fits above zero | Unchanged mean difference |
|---|---:|---:|---:|---:|
| Keep all | +1.588 | +1.166 to +2.026 | 8/8 | −.070 |
| Immediate | +.539 | +.082 to +.972 | 6/8 | −.062 |
| One rate | −.205 | −.451 to +.017 | 3/8 | +.047 |
| Fixed pair | −.250 | −.581 to +.128 | 2/8 | +.466 |
| Surprise rule | +.592 | +.104 to +1.059 | 6/8 | −.036 |

The gradual advantage over the immediate regulator was larger when the useful sensory property changed. With a simple reversal of material effects the immediate approach did better on average. Over all four changes, net return with gradual regulation ranged from .191 to 3.695. The benefits of the learned retention mechanisms depend on both the environment and the controller that acts on their output.

This is an experiment about adaptation within a life. Energy does not terminate a life in this habitat, and there is no reproduction. The actor encountered a longer lifetime and new memory dynamics without additional training. Joint training could change the result.

## Reproduce

Use the [framework setup](../README.md#reproduce). The audit checks input archives and recomputes the comparisons from the per-world contact, movement and query records. The last command runs fresh trajectories in a separate directory. The original runs used CUDA.

```bash
python -m alife.experiments.relearning --out results/relearning --audit
python -m tools.plot_relearning
python -m alife.experiments.relearning --device cuda --out runs/relearning-repeat
```

---

**Related experiment** · [Which animal learns more from the same experience?](sampling.md)
