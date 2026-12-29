# Does an organism gather the evidence its memory needs?

[Artificial Life](../README.md) · [Study 49 in the research log](README.md#49--which-animal-learns-more-from-the-same-experience) · [Glossary of experiments](../GLOSSARY.md#experiments)

> Two animals with different memories will choose different paths. We can replay the experiences each collected to the other animal. That separates being good at finding evidence from being good at learning from it.

[Design](sampling-design.md) · [Receptor capture](../alife/analysis/contacts.py) · [Experiment](../alife/experiments/sampling.py) · [All fitted sets](../results/sampling/summary.json)

Changing how a body remembers also changes what it encounters. **In all seven follow-up fits the gradual updater gathered more useful experience, while the immediate updater interpreted a given experience better on average.** These advantages nearly canceled when each used its own history.

One example shows why the distinction matters. The immediate updater's forecast loss was .488 with its own experiences. Give it the gradual updater's experiences from the same world and the loss fell to .425. A third body with fixed retention rates collected a history that brought the immediate updater down to .406. Lower loss means greater probability assigned to the actual outcome.

![Numbers of gains and injuries, loss for all nine pairings of collector and reader, and the two contributions to the total difference](../results/sampling/sampling.png)

## Cross the histories

The [movement study](relearning.md) found that three memory systems made different gains and suffered different injuries in changing environments. We ran them again in fresh worlds. They all used the same trained movement controller within a set. The difference was how they updated the influence of earlier records and the scores assigned to four ways of comparing sensory readings.

For 192 ticks, either a material's appearance or its speed determined its effect on contact. We continued each life for another 192 ticks after reversing the signs, switching to the other cue or leaving the environment alone. The actor could move throughout. At the moment of the change its first action was identical across the three futures.

Each history contains the actual touch and feedback the body received, including mixed measurements from simultaneous contacts. Replay starts before the first experience. All three readers process every history with no influence over the original actions. Every 48 ticks we ask the same 16 questions about independently drawn appearances and speeds from that world. Each answer is a probability of gain or injury. The reader's predictions never reach the moving body.

A [replay check](../alife/experiments/sampling.py) compared each body's original query loss with the loss reconstructed from its own readings. At the stored precision of one millionth, the largest difference was zero across every fit, world, branch and checkpoint. A preliminary implementation had produced differences up to three millionths. The final experiment uses contiguous measurement tensors in replay. The [archives](../results/sampling/) store per-world trajectories, coverage counts and losses. Rerunning the simulation reconstructs the individual readings.

## What each reader learned from the same evidence

Each cell is average negative log probability of the correct outcome after the boundary. The mean weights the two reversals and two cue switches equally, then averages the seven follow-up fits. The diagonal uses each body's own contacts.

| Moving body | Gradual reader | Immediate reader | Fixed reader |
|---|---:|---:|---:|
| Gradual | **.478** | .425 | .510 |
| Immediate | .553 | **.488** | .570 |
| Fixed | .461 | .406 | **.493** |

When the environment stayed the same, collection made much less difference between the learned regulators. The gradual and immediate readers reached .356 and .302 on the gradual history, .360 and .305 on the immediate history. On the fixed history the same readers reached .336 and .285.

| Moving body after change | Tactile events | Gains | Injuries | Clean materials seen | Both speed ranges | Both outcomes |
|---|---:|---:|---:|---:|---:|---:|
| Gradual | 7.130 | 4.953 | 2.199 | 3.148 | 86.2% | 85.8% |
| Immediate | 5.889 | 4.102 | 1.808 | 2.801 | 74.4% | 77.9% |
| Fixed | 7.693 | 5.333 | 2.379 | 3.270 | 88.8% | 87.6% |

Only feedback from new contacts that had reached the body by the end of the segment counts here. A touch on the last tick is still waiting to be sensed. On average .019 to .022 events per life contained multiple contacts. These enter memory as a single mixed event and are excluded from the material and speed coverage measures. The observer counts the number of distinct clean tactile signatures among four materials and divides speeds at .105. The actor receives a continuous measurement.

## Two opposing effects

We first held the reader constant and measured the loss saved by using the gradual body's history, averaging over both learned readers. We then held each of those histories constant and measured the loss saved by using the gradual reader. Their sum gives the difference when each body supplied its own experience. Positive values favor the gradual updater.

| World | Collection | Interpretation | Sum |
|---|---:|---:|---:|
| Material reverses | +.091 | −.135 | −.044 |
| Speed reverses | +.072 | −.110 | −.038 |
| Material to speed | +.071 | −.025 | +.045 |
| Speed to material | +.042 | +.036 | +.078 |
| Four changes | **+.069** | **−.059** | **+.010** |
| Both unchanged | +.003 | −.055 | −.051 |

Under the four changes, the descriptive 95% intervals were +.037 to +.105 for collection, −.085 to −.032 for interpretation and −.010 to +.030 for the sum. The gain from collection was .013 smaller with the immediate reader than with the gradual reader. When speed gave way to appearance, the gradual updater had an advantage even in interpretation. An average across all changes conceals this exception.

We reserved the first fitted controller, 154011, because it had motivated the question. Its estimates in the new worlds were +.079, −.026 and +.053, respectively. The intervals resample only the other seven trained sets, paired across treatments, with 32,768 draws and seed 157151. Each fit used 1,024 common worlds from seed 157137. [All comparisons](../results/sampling/summary.json) include the individual results and interaction.

The transfer tells us the value of the evidence to a reader under a fixed sequence. It cannot tell us that a body sought out informative encounters, which aspect of the evidence mattered most, or whether a freely moving recipient could have collected the same history. A useful next test is to vary the supply of otherwise inaccessible experiences and measure the cost of each extra contact.

## Reproduce

Use the [framework setup](../README.md#reproduce). The audit recomputes every contrast and checks the stored agreement between replayed and live forecasts. The separate rerun performs capture and replay again.

```bash
python -m alife.experiments.sampling --out results/sampling --audit
python -m tools.plot_sampling
python -m alife.experiments.sampling --out runs/sampling-repeat --device cuda
```

---

**Related experiment** · [Can a changing world favor offspring that forget faster?](seasons.md)
