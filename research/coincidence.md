# Can smell retrieve a memory formed through sight?

[Artificial Life](../README.md) · [Study 58 in the research log](README.md#58--can-a-smell-bring-back-a-visual-memory) · [Glossary of senses](../GLOSSARY.md#senses)

> Light and odor can come from the same material. A creature stores a meal or injury under what the material looked like. Can a blend of smells point it to the right experience when it can no longer see?

A stationary body sees two materials on separate occasions. One gives a gain when it touches the body. The other hurts it. Now we let the body sense only a mixture of smells. Can it tell which experience to recall?

**It predicted the right outcome 72.8% of the time.** It reached 88.6% when the returning surface was alone and 64.5% in a crowded scene. Replacing both materials with unfamiliar ones reduced performance to 49.2%.

[Design and pilot](coincidence-design.md) · [Sample both senses](../FRAMEWORK.md#share-memory-keys-between-senses) · [Encoders](../results/coincidence/encoders/) · [Stored measurements](../results/coincidence/evaluation/)

![Accuracy with the original pairings, independent training and reflected keys, and changes in the scene](../results/coincidence/evaluation/coincidence.png)

## What connected the senses?

Each moving surface reflected six light bands. It also left a trail containing nine compounds. A fixed nonlinear relationship linked the two physical signatures. The eye received an occluded panorama. Eight points on the rim of the body measured a mixture of old releases from all the surfaces. No source identity, material label or object position reached the brain.

We trained two separate [encoders](../alife/neural/coincidence.py) to reconstruct their own four-frame receptor histories and to identify which two histories occurred together. The encoders never saw an injury or gain during training. They learned to express a scene as 12 numbers that could address the same private memory.

Then we froze the weights. Each new individual experienced two fresh materials. A coin determined which one helped. In each encounter, just one sense wrote a key before the contact and the actual effect completed the record. We provided two slots and a fixed similarity calculation. The body had to use its own records to tell what the returning material meant.

Each record pair faced two tests. The two scenes were physically identical except for the signature of the approaching material. We supplied a new bearing, background and sensor noise relative to the earlier contacts. The body had no feedback before answering. It could get one answer right by always guessing the same sign. To get both right it had to change its answer when one material changed.

## Eight pairs of fitted encoders

| Write with | Read with | Synchronized | Shuffled | Difference in points [95% interval] |
|---|---|---:|---:|---:|
| Sight | Smell | 72.78% | 44.72% | +28.06 [27.10, 28.97] |
| Smell | Sight | 75.56% | 43.87% | +31.69 [30.78, 32.66] |
| Sight | Sight | 71.63% | 69.09% | +2.53 [2.02, 3.19] |
| Smell | Smell | 76.55% | 58.27% | +18.28 [16.98, 19.40] |

All eight training pairs favored synchronized learning for sight to smell. The score for getting both right averaged 46.2% versus 2.0%. A zero prediction earns half credit, and the score for both is the product of the two credits. Mean signed evidence, the reader output multiplied by the actual sign, was +.12851 versus −.00011 on a scale from −1 to +1.

The shuffled score was below chance. The original control shifted the odors by one row in each batch. This made the true smell one of the wrong answers. With nearly zero evidence, even a small bias could affect the sign. The comparison with this control **overstates the improvement over a neutral baseline**.

## Test the link separately

We added [two follow-up controls](coincidence-design.md#follow-up-controls-after-seeing-the-main-results) on a fresh sample of 4,096 histories. First we trained using independent batches of smells so the corresponding odor never entered the matching problem. Then, in a separate test, we kept both synchronized encoders intact and randomly reversed the signs of some coordinates of the odor key for each individual. The same transformation applied on every reading and writing of an odor key. This preserved every comparison between two odors, and left sight untouched.

| Second sample | Sight to smell | Smell to sight | Sight to sight | Smell to smell |
|---|---:|---:|---:|---:|
| Synchronized | 72.42% | 74.51% | 70.60% | 76.30% |
| Independent scenes during training | 49.76% | 49.59% | 69.34% | 58.16% |
| Reflect the trained odor keys | 49.69% | 49.74% | 70.60% | 76.30% |

The two same-sense columns agreed exactly between the intact and reflected systems in every stored batch. The advantage of the intact system was **22.66 points** [21.93, 23.42] over independent training and **22.73 points** [22.50, 22.95] over reflected keys. The second comparison specifically implicates the alignment between the senses.

A separate source of uncertainty is which scenes we drew. Holding the eight trained pairs fixed and resampling the 32 shared groups of 128 individuals gave intervals of [21.96, 23.33] and [21.91, 23.52] points for the same two differences. These intervals address one source of variation at a time.

## Change what the body senses

The original memories stayed fixed. Only the return scene or receiving body changed.

| Sight to smell, synchronized | Correct | Both correct | Signed evidence |
|---|---:|---:|---:|
| Ordinary, contact in 2.5 ticks | 72.8% | 46.2% | .129 |
| No other surfaces | 88.6% | 78.2% | .323 |
| Ten candidate surfaces | 64.5% | 29.4% | .064 |
| Current of speed .09 | 71.5% | 43.5% | .125 |
| Contact in .5 tick | 83.3% | 67.5% | .235 |
| Contact in 4.5 ticks | 62.3% | 24.9% | .049 |
| Radius .05 with three smell receptors | 74.3% | 49.3% | .145 |
| Two unrelated materials | 49.2% | 12.0% | −.001 |
| Returning surface removed | 50.0% | 0.0% | .000 |

Changing the body also changed its contact distance. This check shows transfer to a smaller array. It does not isolate the benefit of receptor count or body size. In particular, the two centers are closer together at the same time until impact. The smell test uses no rays. The smaller body's 32 rays are relevant to the tests where it reads with sight.

## What the experiment leaves open

This body had no steering policy. We provided the shared timing, the association rule and a stable physical relationship between senses. The mechanism can retrieve a personally experienced consequence across senses. It might fail when a trail outlasts its source, a different material produces the same smell, or a previously learned relationship changes. A body that can retrieve a memory must still learn when to trust it and what to do.

The average matching loss over the final 50 training updates was 1.408 for synchronized training and 4.852 for both controls, near the uniform loss for 128 choices. Normalized reconstruction errors for light and odor were .119 and .019 after synchronized training and .083 and .005 after shuffled training. The encoders that best reconstructed each input did worse at recalling an experience through a different sense.

## Reproduce

The [main summary](../results/coincidence/evaluation/summary.json) and [follow-up summary](../results/coincidence/evaluation/controls/summary.json) include results for every fit. Each fit used the same 4,096 private histories in a sample, with two probes per history and condition. Unless indicated otherwise, intervals are descriptive percentiles of 32,768 resamples of the eight training seeds. The pilot is separate.

The first command checks the training archives. The next two repeat all memory experiments on CPU, including comparisons with the saved batch measurements and summaries.

```bash
python -m alife.experiments.coincidence --out results/coincidence/encoders --modes together shuffled independent --audit
python -m alife.experiments.evaluate_coincidence --root results/coincidence/encoders --out results/coincidence/evaluation --audit
python -m alife.experiments.evaluate_coincidence --root results/coincidence/encoders --out results/coincidence/evaluation --controls --audit
python -m tools.plot_coincidence
```

To start with new weights under `runs/`, run the training and evaluation commands below. Omit `--device cuda` for CPU training. Different devices can produce different draws and fitted policies.

```bash
python -m alife.experiments.coincidence --device cuda --modes together shuffled independent --resume
python -m alife.experiments.evaluate_coincidence --resume
python -m alife.experiments.evaluate_coincidence --controls --resume
```

---

**Related experiment** · [Can each animal learn how its own nose is wired?](rewiring.md)
