# Can a body find food when nothing aims at it?

[Artificial Life](../README.md) · [Study 90 in the research log](README.md#90--can-an-animal-that-dodges-danger-also-find-food) · [Glossary of worlds and bodies](../GLOSSARY.md#worlds-and-bodies)

> Moving food sometimes reaches an animal that stays still. In this world the animal has to close the whole gap itself. We can follow the path to its first meal and check whether it finds enough more to live.

**Sometimes.** When all food stayed still, the body reached a meal in 31.98% of lives. Without vision it reached one in 20.37%. Vision added **3.89 steps** of life on average, yet 93.28% of individuals still starved. Being able to use a familiar visual signal did little to solve the full search problem.

[Design](scatter-design.md) · [Habitat](../alife/habitats/scatter.py) · [Reconstruct encounters](../alife/analysis/scatter.py) · [Trials and estimates](../results/scatter/)

![Time alive with stationary food, benefit from vision across three movement settings, and how much of the recall benefit depends on predictable materials.](../results/scatter/scatter.png)

## When the body must do the moving

In the [original habitat](risk.md), a surface regularly approached the body. Here 36 surfaces lie scattered across a periodic square. Each disappears on contact. The eye still measures the whole panorama. Every new life starts with empty memory. The same trained controller can use its own encounters to learn which of four random materials damage it. We gave it no training here.

The planned comparison used the buffered controller with stationary food. A blinded copy sees only zeros on the optical channels. It can still feel contact, use its earlier experiences and sense its own stores. We also tested uniform movement and rest. One step is earned for each decision survived, up to 64. Even a fatal meal counts as contact.

| Condition | Steps alive | Reached a meal | Survived to end | Meals | Damaging meals | Starved | Died of injury |
|---|---:|---:|---:|---:|---:|---:|---:|
| Intact | 20.58 | 31.98% | 2.73% | .520 | .217 | 93.28% | 3.99% |
| Recall blocked | 19.91 | 31.98% | 1.06% | .450 | .219 | 94.77% | 4.17% |
| Reserve readings fixed | 15.65 | 10.20% | 0.11% | .126 | .055 | 97.14% | 2.75% |
| Blind | 16.68 | 20.37% | 0.01% | .242 | .119 | 95.45% | 4.53% |
| Random | 16.72 | 20.74% | 0.01% | .248 | .125 | 95.26% | 4.73% |
| Rest | 15.02 | 0% | 0% | 0 | 0 | 100% | 0% |

The gain in time alive from vision was 3.89 steps [2.21, 5.72]. Every fit gained time. Development fit 197011 gained 6.67 steps and is excluded throughout.

| Training seed | 197017 | 197029 | 197037 | 197049 | 197061 | 197071 | 197079 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Intact minus blind | +8.33 | +1.67 | +5.40 | +4.50 | +0.50 | +3.57 | +3.30 |

Recall cannot help with the very first meal because no record exists. We checked that blocking it left the sequence of commands through first contact unchanged in every life. After that point, recall helped the buffered controller survive another .662 steps [.331, 1.023] on average over all starts.

## Does recognizing a particular material matter?

Shuffling the injury assignments across the 36 surfaces breaks the reliable link between appearance and damage. It preserves the number of hazardous objects and all starting geometry. A body can still experience unlucky or informative sequences by chance. We checked that every first encounter matched the original, up to the different outcome.

On stationary ground, recall was worth .386 steps even after shuffling. Subtracting that from .662 leaves **.275 steps** [.074, .499] attributable to the greater predictability of the intact world. This is a difference between paired effects. All calculations use unrounded values. Treating the whole recall effect as evidence of material recognition would overstate it.

We then let every surface drift on its own heading. In a third setting each body also had inertia. It kept 80% of its previous velocity and added 20% of the requested velocity. Neither change affected the available commands or the eye. The original controller reached a meal much more often when the surfaces moved. In the drifting world even a motionless body reached one in 64.98% of lives.

| Buffered controller | Steps alive | Reached a meal | Survived | Meals | Damaging meals | Starved | Died of injury |
|---|---:|---:|---:|---:|---:|---:|---:|
| Drifting | 29.86 | 71.71% | 16.82% | 2.188 | 1.010 | 55.15% | 28.03% |
| Drifting with inertia | 25.85 | 67.03% | 10.66% | 1.840 | .902 | 60.13% | 29.21% |

The following gains are in steps alive. Vision compares intact with blind. Recall compares intact with blocked. The last column subtracts the recall gain after shuffling from the gain with predictable effects. Instant regulation keeps neural recurrence and omits passive dynamics. The unfelt controller was trained with both reserve readings held at half capacity.

| Controller | Setting | Vision | Recall | Extra recall gain from predictability, 95% interval |
|---|---|---:|---:|---:|
| Buffered | Still | 3.89 | .662 | .275 [.074, .499] |
| Buffered | Drifting | 5.66 | .701 | .762 [.316, 1.229] |
| Buffered | Inertial | 1.80 | .120 | .120 [−.110, .367] |
| Instant | Still | 4.50 | .941 | .195 [.054, .342] |
| Instant | Drifting | 6.36 | .613 | .329 [.088, .618] |
| Instant | Inertial | 2.30 | .295 | .122 [−.049, .322] |
| Unfelt | Still | .79 | .686 | .333 [.198, .501] |
| Unfelt | Drifting | 1.69 | 1.064 | .967 [.311, 1.710] |
| Unfelt | Inertial | .29 | .194 | .164 [−.269, .596] |

With inertia, all three intervals on the last measure include zero. Time to turn, actual contact opportunities and sensory histories all change. We have no reason to assume that a signal which aided avoidance on the original body can steer every other body just as effectively.

## Reproduce

Use the [repository environment](../README.md#reproduce) with the [temporal eyes](../results/looming/policies/), [visual controllers](../results/risk/policies/) and [recorded worlds](../results/scatter/). Each of seven follow-up fits contributes 1,024 new worlds with starting scenes generated on CPU and movement on CUDA. Average over all worlds per fit. Pointwise 95% intervals resample the fits 32,768 times. The comparisons beyond buffered vision on still ground are exploratory.

```bash
python -m unittest tests.test_scatter
python -m alife.experiments.scatter --out results/scatter --audit
python -m alife.experiments.scatter --out results/scatter --device cuda --reproduce
python -m tools.plot_scatter
```

The audit reconstructs trajectories from commands, checks swept contact, recovers both reserves, verifies the timing of death and tests the paired first encounters. Reproduction also runs the eye, memory, regulation and motor choices again.

---

**Related experiment** · [Is it harder to share food or to see the competition?](visible-rivals.md)
