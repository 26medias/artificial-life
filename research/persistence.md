# An earlier chemical deposit can carry information into a later decision

[Artificial Life](../README.md) · [Study 19 in the research log](README.md#19--how-long-can-a-trace-outside-the-body-matter) · [Glossary of brains and memory](../GLOSSARY.md#brains-and-memory)

> A scent can linger, or the animal can keep renewing it. We can exchange older chemical deposits between two simulations while leaving the latest release alone. This lets us ask how far into the past a smell can reach.

A local trace need not last long to affect behavior. A release might stimulate another release, passing information forward one tick at a time. To test for storage in the environment itself, we let individuals experience a contact, then exchanged **only deposits older than one tick** with a twin that had the opposite experience. Neural state and the newest deposit stayed intact. From that point onward, each individual sensed and acted normally.

Across 128 fresh populations this single intervention reduced the exposed body's chance of beneficial intake by **21.45 percentage points** on average. The 95% percentile interval from 64 matched population indices was **19.26 to 23.73 points**. Old deposits still influenced the decision even though the individual could respond to the change, emit new traces and update its internal activity.

[Design](persistence-design.md) · [Simulation and analysis](../alife/experiments/persistence.py) · [Fresh populations](../results/persistence/fresh/) · [Exploratory results](../results/persistence/original/)

![Effects of exchanging older and more recent deposits at several times, paired loss by population and time-limited chemistry](../results/persistence/deposits.png)

## Transfer a component of a world

These organisms evolved with access to their own emissions and no chemical contact with a partner. The bodies, fixed positions and diffusion law are described in the [selection study](origin.md). Each test takes a pair of possible lives with the same genes, material, site orientations and spatial positions. One initial contact helps, the other hurts. The body receives this one tick of feedback at tick one. Intake sites fill at tick six. There is no subsequent difference in physical readings except what comes through the field.

The two compounds diffuse linearly. We can therefore reconstruct the whole concentration field as the sum of the last release after one diffusion update and the field left by all earlier releases. At one time only, exchange any combination of the private activations, newest contribution and older contribution between the two possible lives. The receptor still sees only their transformed physical sum. At the next tick, deposits reflect the organism's new actions, even if they differ from both original histories.

At tick two, the only older deposit was made before the first consequence reached the receptors. Exchanging that component changed no choices. At tick three the first consequence-dependent release had moved into the older component. Exchanging it now had the largest average effect.

| Tick of one-time exchange | Independent parents, older | Independent, most recent | Same parent, older | Same parent, most recent |
|---|---:|---:|---:|---:|
| 2 | .908 | .532 | .833 | .526 |
| 3 | .616 | .763 | .590 | .724 |
| 4 | .633 | .751 | .611 | .752 |
| 5 | .653 | .791 | .648 | .749 |
| 6 | .766 | .847 | .733 | .791 |
| Intact | .908 | .908 | .833 | .833 |

Numbers are the probability of beneficial intake for the exposed body, averaged over all 32 worlds and 128 pairs per population, then over populations. The primary loss averages ticks three through six. It was .241 for independent draws and .188 for siblings. In the first set the effect was positive in all 64 populations. In the second it was positive in 58, absent in four and negative in two. All 64 differences averaged within a matched index were positive. The [summary](../results/persistence/fresh/summary.json) retains each difference. The earlier 64 isolated populations that motivated this follow-up had shown a loss of .182.

## What if every deposit vanishes after one step?

| Physical or sensory intervention | Independent | Same parent |
|---|---:|---:|
| Normal | .908 | .833 |
| Retain only the last deposit | .714 | .671 |
| Retain only the last and rescale its response | .729 | .688 |
| Suppress all scent readings | .579 | .564 |

The second intervention removes all delayed contributions on every tick. The third rescales the one remaining response to reproduce the concentration of an uninterrupted constant release from birth. The adjustment helps a little. It cannot reproduce a pulse or an intermittent sequence. These interventions change the controller's sensory distribution and therefore provide a weaker test of information storage than exchanging a real component between twins.

## Verification and limits

The [full-grid test](../tests/test_persistence.py) explicitly diffuses the previous field and a new deposit separately, exchanges them and steps the general simulator. It checks choices against the fast [impulse response](../alife/spatial/transport.py) calculation for all eight exchanges and five times. Exchanging all components must recover the opposite twin, and resuming an unaltered life must leave the decision unchanged. We also matched the original populations' final-tick results to the earlier [receptor intervention](field-memory.md) trial by trial.

This establishes a functional contribution of persistent chemical deposits in this particular world. The release may be useful without deliberate planning. Exchanging parts of two histories can create an unusual combination. Other signals and physical timing could change the result. The 128 populations here are the self-only subset of the [pathway experiment](field-memory-design.md). They are fresh relative to the original selection study and shared with that pathway analysis.

## Reproduce

```bash
python -m alife.experiments.persistence --experiment original --reference results/field-memory
python -m alife.experiments.persistence --experiment fresh
python -m alife.experiments.persistence --audit --out results/persistence/original
python -m alife.experiments.persistence --audit --out results/persistence/fresh
python -m unittest tests.test_persistence tests.test_transport
python -m tools.plot_persistence
```

Each archive stores a tensor indexed by population, intervention time, trial and pair. Each of the first five time slices packs eight binary outcomes, one per exchange, into a byte. The last slice packs the three lifespan controls. The summary specifies the bit order. The plot requires NumPy and Matplotlib.

---

**Related experiment** · [Can a neighbor remind you of your own experience?](return.md)
