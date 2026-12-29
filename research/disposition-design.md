# Can a newborn respond to a danger that only its ancestors encountered?

[Artificial Life](../README.md) · [Plan 105 in the research log](README.md#105--can-a-newborn-avoid-something-that-hurt-its-ancestors) · [Glossary of evolution](../GLOSSARY.md#evolution) · [Read the results](disposition.md)

> Before a newborn has its first meal, we can watch its reaction to a material its ancestors encountered. Children inherit connections between appearance and movement. Each starts with an empty record of personal experiences.

A [moving learner](risk.md) used experience of a material and signals from its own body to guide its next choice. A [competition test](visible-rivals.md) let several such bodies share a finite meal supply. Now let those bodies have children, live alongside their descendants, compete for replenishing supplies and die. Can a population come to avoid particular appearances before anyone in a new generation has personal experience of them? Can one encounter counteract that tendency?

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

The [second check](../results/disposition/threshold-18/) selected **144 slots and a threshold of 18**. At this supply a median of 1,425.5 births can coexist with most parents dying young. Of 66,102 deaths, only 19 were due to the maximum age. The following counts use the same allocation of draws as the first check. Lives diverge once an extra birth changes the population.

| Surface slots | Occupied at 256 | At 1,024 | At 2,048 | Median births | Starvation | Injury | Age |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 48 | 6 | 0 | 0 | 46 | 2,434 | 443 | 0 |
| 64 | 24 | 0 | 0 | 89.5 | 4,567 | 1,334 | 1 |
| 80 | 48 | 11 | 2 | 229 | 12,687 | 5,231 | 9 |
| 96 | 47 | 35 | 19 | 943.5 | 26,638 | 15,331 | 24 |
| 112 | 48 | 43 | 32 | 1,262 | 30,632 | 23,303 | 28 |
| 144 | 48 | 46 | 42 | 1,425.5 | 30,439 | 35,644 | 19 |

## Inheritance test

Use the same policies and supplies for two histories. In **stable** worlds the four materials have their original effects for the full run. In **random** worlds draw a fresh 50% chance of injury for each released surface, independently of its light. Keep the unused assignment of two materials per world as arbitrary test labels. Both treatments begin with the same spectra, positions and motor draws. The histories can subsequently diverge. In neither case do we rank bodies, pick parents or fit weights during the run.

The added [connections](../alife/neural/disposition.py) apply a 3 × 6 matrix to the normalized local spectrum. Apply the hyperbolic tangent to each of the three results before adding them to the three recalled values. This is a signed contribution to neural inputs, with no interpretation imposed on the inherited weights. The same operation runs everywhere the eye samples. Each of 18 coordinates independently mutates with probability 1/18 at each birth, by a normal increment with standard deviation .16, limited to [−1.5, 1.5] after addition. Repeat the same process with separate draws for a silent set. Save all changes down the family tree. Neither set has an explicit energy cost.

Start 96 new independent squares per policy and history. Use seed 60,500 above the policy seed. Record the population at steps 64, 256, 512, 1,024 and 2,048 in blocks of 32. Account for every birth, exit, meal and reserve debit. Check that surviving adults keep the same weights and newborns match the recorded parent and mutations. Use the first policy 197011 for development. Reserve the other seven for follow-up. Keep all populations including extinctions.

## Test the newborns separately

Take the genes of **every body alive after step 2,048** and use them to develop a new body in isolation. Copy the weights exactly without further mutation, and never copy a contact or any other private state. Some donors may be related or have identical genes. In separate branches use the connections that affected their ancestors, the silent copy from those same births, or a matrix of zeros.

Give each newborn four approaches from each of its world's four materials, one new life per approach. Use seed 70,500 above the policy seed. Keep the approach geometry, optical noise and motor draws identical across materials of a given donor and repetition. Start .9 units away with a lateral offset of up to .08. Count any contact within eight choices including a fatal one. A surface vanishes on contact. The body receives no other source of experience during the approach. Use two initial needs in separate tests.

- A vulnerable body starts with 24 energy and six integrity. An injurious contact within eight moves kills it.
- A hungry body starts with eight energy and 28 integrity. It needs a meal to survive eight moves.

For the **first approach** begin with no sensory history. For the **return** tests first force one contact with the same material. Make this earlier contact either harmless or injurious. Restore full reserves immediately after the contact, hold the body stationary for seven more steps, and then set its starting need. Leave the memory and the internal signals untouched. The approach, stores and random numbers are the same under both past experiences. Compare the two histories to measure the effect of individual experience. Also compare the earlier outcomes that agree and disagree with the original assignment. We can ask whether an ancestral preference remains when an individual's experience contradicts it.

## Analysis fixed before the inheritance runs

For each body compute the contact rate with originally harmless materials minus the contact rate with originally injurious materials, called the gap. A positive gap indicates greater contact with the originally harmless materials. In random worlds there was no stable relationship to learn, so the grouping is arbitrary. Average over donors within each occupied world. Define the **primary contrast** as the gap using the expressed genes minus the gap using their paired silent copy, in stable worlds for a vulnerable newborn's first approach. Count extinct worlds as zero for this difference. This specifies an effect per founding population. Show survival and estimates among occupied worlds separately. Leave conditional estimates undefined for a policy with no donors.

Report the analogous contrast in random worlds, its difference from stable worlds, the zero-matrix control, sensitivity to current need and both outcomes of prior contact as secondary analyses. For each comparison first average within a policy, then give each of the seven follow-up policies equal weight. Use descriptive pointwise 95% intervals from 32,768 paired draws of whole policies with seed 257201. Exclude development throughout. The assay can reveal a response to an ancestral material under a new arrangement. A selective response alone does not establish that descendants would prevail in a new contest.

## Development with policy 197011

Both calibrations reproduced on the RTX 3080. We now have a complete pair of [family histories](../results/disposition/populations/) and [first encounters](../results/disposition/evaluation/) for the development policy. The population recorder checked each settlement against its costs, contacts, adult weights and newborn state. On CPU we rebuilt each descendant's genotype from the founders, parent links and changed coordinates. The newborn contact audit uses the commanded movements and starting geometry. No test outcome is used for further learning in the population.

| Assignment during evolution | Total births | Occupied at 2,048 | Living donors | Founding families left | Mean generation among donors |
|---|---:|---:|---:|---:|---:|
| Stable | 125,015 | 76 of 96 | 1,103 | 76 | 99.29 |
| Random | 132,335 | 88 of 96 | 1,331 | 88 | 104.40 |

The first-approach gap for vulnerable newborns with their active connections was 5.91 points per founding population in the stable worlds. Switching to the silent copy gave 1.35, a difference of **4.56 points**. In the random worlds the corresponding difference was 2.70 points. This gives 1.86 points for stable minus random in development. Those worlds had no reliable relationship between the test groupings and earlier injuries.

Here are the contact rates **among occupied worlds only** in the stable condition. Each donor contributed four fresh lives per material and test. For the first encounter we split contacts according to ancestral assignment. For the return we compare two earlier outcomes on every material.

| Need and connections | First, originally safe | First, originally harmful | Return after meal | Return after injury |
|---|---:|---:|---:|---:|
| Vulnerable, active | 49.44% | 41.97% | 83.85% | 17.61% |
| Vulnerable, silent copy | 41.07% | 39.36% | 75.83% | 16.14% |
| Vulnerable, zero | 26.49% | 26.38% | 94.62% | 8.39% |
| Hungry, active | 99.76% | 98.70% | 99.88% | 85.16% |
| Hungry, silent copy | 98.93% | 98.80% | 99.92% | 77.49% |
| Hungry, zero | 100% | 100% | 100% | 94.41% |

The active connections increased contacts with **both** groups of materials compared with the zero matrix. We need to separate a general tendency to approach from discrimination. With the active connections the gap among vulnerable copies was 71.30 points when the earlier outcome agreed with the original assignment. It was −61.18 points when it contradicted that assignment.

Leave the protocol unchanged. Exclude this development policy from estimates. Use all seven remaining fits, including any with no survivors. We record the choice on each movement through first contact, with a separate flag for the contact itself. The final approach uses the test grouping for its actual effect in both conditions. Nothing about that effect can change a decision before contact.

[Population run](../alife/experiments/disposition.py) · [Newborn test](../alife/experiments/evaluate_disposition.py) · [Rebuild family histories](../FRAMEWORK.md#rebuild-every-parent-link-and-mutation)

## Follow-up control check

The [additional diagnostic and replication](disposition-check.md) were specified after observing the original random-history controls.
