# Can a newborn respond to a danger that only its ancestors encountered?

A [moving learner](risk-design.md) used experience of a material and signals from its own body to guide its next choice. A [competition test](visible-rivals-design.md) let several such bodies share a finite meal supply. Now let those bodies have children, live alongside their descendants, compete for replenishing supplies and die. Can a population come to avoid particular appearances before anyone in a new generation has personal experience of them? Can one encounter counteract that tendency?

## Keep three kinds of change separate

- **Trained across lives.** Freeze each of the eight buffered visual policies from the risk study. The encoder, recurrent regulator, memory operations and motor mapping stay the same throughout a run. These controllers have experience with the geometry and statistics of other materials.
- **Acquired during a life.** Each individual starts with empty visual history and contact records, zero concentrations and no inherited activity. A contact can change both short-term signals and an association retrieved on subsequent sightings. No ancestral experience is copied into these records.
- **Inherited with variation.** Give the body an extra set of connections from the six optical measurements at each bearing to the same three inputs that normally receive the result of a memory lookup. Start every connection at zero. Offspring can inherit mutations. Every bearing shares the same weights within one body. The contribution can have either sign and persists after the body makes a memory. No direction of movement is specified. A second, silent copy mutates independently on the same family tree.

Neither set of connections has access to material identity, the assignment of injury, family marks, a table of sources or an indicator for other organisms. A neighbor can occlude light and send the same six kinds of measurements to the eye. The experimenter knows which materials cause injury.

## Before varying the connections

First find a supply at which these bodies can keep a population alive with **both sets of connections at zero**. Do this with the first policy, 197011, and reserve the other seven for independent runs. Do not use any discrimination or inheritance measure to choose the habitat.

Use 48 periodic squares with seed 257001, 12 founders, room for 16 and 2,048 steps. Record counts at 64, 256, 512, 1,024 and 2,048. The side is 5.2, the eye reaches 2.2, and body and material radii are .085 and .115. Surfaces drift at constant speed sampled uniformly from .105 to .155. A surface goes to the first body to touch it in a step. For vacant surface slots, try to release a new surface at a random place with probability .20 each step. A placement overlapping a surviving body fails. The four underlying spectra and which two cause injury persist for the whole run. Each surface gets independent optical noise. A simultaneous meal can mix spectra on the skin.

Each step costs one energy and repairs one unit of integrity. A meal adds 14 energy. A damaging meal also takes 18 integrity. Apply all changes before limiting energy to 24 and integrity to 28. A zero in either store ends life. The maximum lifespan is 128 decisions. Founders start with 16 energy and full integrity. From age eight a body with at least 22 energy after a decision can offer to reproduce. Pay 12 energy only on acceptance. If space is scarce, allocate free slots by lottery among requests. A child starts .30 units from the parent in a uniformly random direction with those 12 energy and fresh tissue at full integrity. Soft bodies may overlap. A birth can put the child in contact with a surface on the next step.

Try 48, 64, 80, 96, 112 and 144 surface slots. Choose the smallest number at which at least 75% of the initial worlds are occupied at 2,048 and the median total number of births across all worlds reaches 120. Report the complete calibration. If none qualifies, record the failure before making another choice. Use separate seeds for the inheritance test and write down the comparisons before running it.

## The first habitat check failed

**No supply met the rule.** These are the complete [census records](../results/disposition/calibration/). The median includes worlds that lost every family. The final three columns are deaths across the 48 worlds through step 2,048.

| Surface slots | Worlds occupied after 256 | After 1,024 | After 2,048 | Median births | Starvation | Injury | Age |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 48 | 1 | 0 | 0 | 25.5 | 1,432 | 370 | 2 |
| 64 | 23 | 0 | 0 | 59.5 | 2,498 | 1,094 | 6 |
| 80 | 41 | 3 | 0 | 153 | 5,266 | 3,454 | 32 |
| 96 | 48 | 22 | 7 | 307.5 | 11,580 | 10,150 | 59 |
| 112 | 48 | 31 | 24 | 877.5 | 15,176 | 17,511 | 74 |
| 144 | 47 | 38 | 31 | 1,071 | 16,737 | 27,495 | 68 |

The highest supply had 31 occupied worlds. We required at least 36. Extra supply also exposes the bodies to more injuries. Death totals depend on how many bodies were alive and how long the population lasted. They cannot by themselves tell us what happened to a particular body's risk.

Check the [census and energy accounting](../alife/analysis/nursery.py) on CPU or generate new histories on CUDA.

```bash
python -m unittest tests.test_nursery
python -m alife.experiments.nursery --out results/disposition/calibration --audit
python -m alife.experiments.nursery --device cuda --capture 4
```

## Can a parent reproduce before the next injury?

Repeat the same six conditions with the same seed and the same acceptance rule. Lower only the energy needed to offer a birth, from 22 to 18. A successful parent still pays 12, so it can have as little as six energy left. A parent that reproduces sooner might also die sooner. Keep maturity, growth, repair, lifespan, initial states and both causes of metabolic death unchanged.

Use `python -m alife.experiments.nursery --birth-at 18 --device cuda --capture 4`. Use no genetic connections in this check either. Retain the original calibration separately.
