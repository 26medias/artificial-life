# What changes when a solitary learner can see its competitors?

[Artificial Life](../README.md) · [Study 93 in the research log](README.md#93--is-it-harder-to-share-food-or-to-see-the-competition) · [Glossary of experiments](../GLOSSARY.md#experiments)

> A neighbor can change a creature’s life by taking food or just by appearing in view. We can make the neighbors invisible while they still eat, or give every animal a private supply while they still see one another.

**The cost of sharing was larger than the cost of seeing competitors.** A body with a private supply and invisible neighbors lived through 30.98 decisions on average. Sharing the supply reduced that to 29.32. Letting it see its competitors too reduced the mean to 29.01. Across seven follow-up fits, the planned effect of visibility was **−.313 decisions** [−.583, −.073].

[Design](visible-rivals-design.md) · [Shared world](../alife/habitats/visible_rivals.py) · [Observer](../alife/analysis/visible_rivals.py) · [Trajectories and estimates](../results/visible-rivals/)

![Changes in time alive when bodies can see competitors, when competitors block or reflect light, and when meals can run out.](../results/visible-rivals/visible-rivals.png)

## Two ways to affect a neighbor

Eight bodies start in the same periodic square with a finite set of drifting surfaces. Their [shared policy](risk.md) trained in solitary lives. They each begin with empty memories and can learn which appearances predict injury. No one gets new policy training here.

A neighbor can consume a meal. With shared supply, the first body to reach it gets it. We resolve ties by lottery. With private supply each body has its own copies of the starting surfaces. A neighbor can still cross the field of view. We changed the light reaching each receptor before encoding the scene. Every neighbor either reflected a common random coating, blocked light without reflecting it, or had no optical effect at all. We call those treatments visible, dark and transparent. The nervous system only receives the resulting images, its own sensations and private state.

## What each body experienced

These are means over all eight individuals at birth, including those that died early. A decision counts if the body was alive when it chose, including the fatal step. The earlier [solitary transfer](scatter.md) counts completed steps survived and permits different initial placement, so direct subtraction from that study would mix several differences.

| Supply | Appearance | Decisions | Meals | Injurious meals | Starved | Died of injury | Survived 64 |
|---|---|---:|---:|---:|---:|---:|---:|
| Shared | Visible | 29.01 | 1.680 | .787 | 68.21% | 20.33% | 11.45% |
| Shared | Dark | 29.35 | 1.684 | .786 | 69.05% | 19.52% | 11.43% |
| Shared | Transparent | 29.32 | 1.682 | .792 | 68.75% | 19.71% | 11.54% |
| Private | Visible | 30.44 | 2.077 | .957 | 57.83% | 25.63% | 16.55% |
| Private | Dark | 30.83 | 2.113 | .970 | 57.54% | 25.49% | 16.97% |
| Private | Transparent | 30.98 | 2.117 | .975 | 57.60% | 25.33% | 17.06% |

With transparent bodies, sharing cost 1.660 decisions [1.344, 1.942] and .435 meals [.378, .487]. Starvation increased and fatal injuries fell. Some of the surfaces a competitor removed would have been dangerous. Losing a race within a single time step accounted for few events. Each individual missed .006 contacts against visible competitors, .015 against dark ones and .010 against transparent ones this way. A surface taken much earlier could still affect the rest of the life.

## Does it matter whether a visible body can actually take the meal?

With private supply the same visible minus transparent difference was −.547 [−.888, −.194]. Subtracting that from the effect under competition gives +.234 [−.275, .683]. We have no clear evidence that being able to take another individual's resources changes the effect of being seen here. Making a transparent competitor dark changed time alive by +.029 [−.178, .226]. Giving the dark body a reflective coating changed it by −.342 [−.757, .032]. Both estimates are uncertain.

| Training seed | 197017 | 197029 | 197037 | 197049 | 197061 | 197071 | 197079 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Visible minus transparent, shared | −.791 | +.031 | −.127 | −.910 | −.100 | −.024 | −.269 |

The development fit gave −.476 and stays separate. The table below also shows the other controllers. Instant regulation retains learned feedback without passive accumulation. Unfelt controllers received constant readings in place of their own reserve levels throughout training and testing. Every column is a contrast in decisions. The last two compare intact recall with blocking the individual's contact memory in shared worlds.

| Controller | Visibility, shared | Visibility, private | Difference, 95% interval | Recall, visible | Recall, transparent |
|---|---:|---:|---:|---:|---:|
| Buffered | −.313 | −.547 | +.234 [−.275, .683] | +.533 | +.308 |
| Instant | −.533 | −.492 | −.041 [−.218, .140] | +.434 | +.466 |
| Unfelt | −.152 | −.034 | −.118 [−.393, .110] | +.675 | +.687 |

The individual could still benefit from its own experiences. The optical treatment changed every body at once. An individual could be distracted, react to a neighbor like a meal, or be affected by how other bodies changed their movements. This comparison does not distinguish those explanations. No controller had been trained among rivals, so the result leaves social learning open.

## Reproduce

Use the [repository environment](../README.md#reproduce) with [trained policies](../results/risk/policies/), [visual encoders](../results/looming/policies/) and [recorded worlds](../results/visible-rivals/). Each of seven fits supplies 256 matched starting worlds. Average the eight individuals within each, then worlds and fits. The pointwise intervals resample entire fits 32,768 times. The primary comparison uses the buffered policy with shared supply and intact recall. Other comparisons are exploratory.

```bash
python -m unittest tests.test_visible_rivals
python -m alife.experiments.visible_rivals --out results/visible-rivals --audit
python -m alife.experiments.visible_rivals --out results/visible-rivals --device cuda --reproduce
python -m tools.plot_visible_rivals
```

The audit reconstructs each movement and every consumed or missed surface from the initial field and command record. It checks reserve balances, survival, paired first decisions and remaining supply. CUDA reproduction checks the sampled policy decisions and winners of any exact ties.

---

**Related experiment** · [Can animals form an apparent flock without ever meeting?](neighbors.md)
