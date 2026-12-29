# Can selection tune a receptor to a body?

[Artificial Life](../README.md) · [Study 05 in the research log](README.md#05--can-evolution-find-a-better-place-for-a-sensor) · [Glossary of evolution](../GLOSSARY.md#evolution)

> Imagine an eye at the end of a limb. If the body glides past a meal before it can stop, it might help to see farther ahead. Here children can inherit a slightly different sensor position. What becomes common among their descendants?

## Hypothesis and protocol

In [the spatial transfer study](mosaic.md), a mismatch between the positions of the receptor tips and the contact point impaired a trained controller. The best of the tested manual placements in the fixed-cohort assay matched the inertial coefficient. Can ordinary reproduction and mortality select a useful placement? Does the result depend on the body?

Only an inherited scalar controls how much current velocity displaces the receptor array. Neither the mutation rule nor the reproductive mechanism is given the motor coefficient as a target. Energy gain, injury, action costs, age, reproductive eligibility, competition for stores and population capacity determine whose descendants persist. A second, unexpressed scalar has the same distribution and mutation rule. Compare the change in absolute distance between each trait and the motor coefficient. Neutral variation naturally travels with an entire genome in a clonal population, so the neutral comparison is informative across independent worlds, not independent within a lineage.

Test two motor coefficients, 0.15 and 0.55. Sample founder traits from a normal distribution with mean 0.45 and standard deviation 0.28, clipped to [0, 1]. Mutation adds zero-mean Gaussian noise with standard deviation 0.04 followed by the same clipping. Compare ordinary inheritance with a control that draws fresh traits independently at every birth. Even the control can display within-generation selection for survival. All runs measure extinction separately.

## Common-environment comparison

At the end of a population run, sample founder and final genomes from each surviving world. Assign each group to a fresh, fixed cohort, with matched initial positions, fields, action quantiles and empty memories. Test both the ancestral and final genes in both motor types. The outcome is mean net benefit in an unseen environment. Compare each evolved population with its own founders, and compare the change at home with the change in the other body. Include the neutral scalar, changes in trait distributions, births, deaths, generations and the number of worlds remaining.

The expected result is body-specific adaptation of the receptor displacement. If a simple growth advantage explains the population count but the advantage disappears in new worlds with fresh memory, the inherited adaptation hypothesis loses support. The experiment does not test the origin of a new sensor or the inheritance of learned memories. The available degrees of freedom, fixed neural backbone and ecological laws are all supplied.

## Sensitivity to extinction

The first runs used a replenishment fraction of 0.12. Most populations with independent redraws died before the final assessment. The comparison between their survivors and the surviving heritable populations is therefore highly conditional. Repeat all runs with replenishment 0.25, holding all other parameters fixed, including the transplant test at 0.12. The higher rate may instead conceal differences in population count through saturation. Preserve both sets of results and inspect the inherited traits directly.

## Results

Ordinary inheritance produced changes in the expressed receptor trait and a body-specific gain when the offspring were tested with empty memories. The controls also showed some improvement. A population can contain selected survivors even if offspring traits are random.

### The first environment eliminated most redraw controls

Each combination starts with 96 worlds for each of five policies, giving 480 runs. World realizations repeat across the five training seeds. For rows with extinctions, trait and transplant summaries are conditional on surviving to tick 1,600. We average the surviving worlds within each policy, then average policies equally.

| Motor inertia | Inheritance | Occupied runs | Reduction in trait error | Home gain | Away gain |
|---:|---|---:|---:|---:|---:|
| 0.15 | Parent plus mutation | 474 | .276 | +.278 | −.013 |
| 0.15 | Redraw | 17 | .048 | +.004 | −.015 |
| 0.55 | Parent plus mutation | 256 | .114 | +.081 | −.032 |
| 0.55 | Redraw | 41 | .040 | +.044 | −.028 |

With 12% replenishment, there were only 17 and 37 instances respectively where **both arms** survived. The first environment shows an important difference in persistence, but leaves little overlap for comparing inherited performance. Carrying a preferred placement can matter to population survival even if no neural parameters change over generations.

### More resources preserve the comparison

With 25% replenishment, every heritable population survived. All but four redraw populations survived. Mean generation among final occupants ranged from 18.6 to 19.7 across conditions. The test gardens still used 12% replenishment and identical empty starting memories.

| Inertia | Inheritance | Occupied runs | Trait error reduction | Neutral error reduction | Founder score at home | Final score at home | Gain away |
|---:|---|---:|---:|---:|---:|---:|---:|
| 0.15 | Parent plus mutation | 480 | .2645 | −.0011 | .2462 | .5157 | −.0176 |
| 0.15 | Redraw | 476 | .0695 | −.0024 | .2458 | .2879 | +.0147 |
| 0.55 | Parent plus mutation | 480 | .1379 | −.0174 | .2801 | .3638 | −.0597 |
| 0.55 | Redraw | 480 | .0251 | +.0055 | .2801 | .3018 | −.0030 |

The paired contribution of inheritance is the final-minus-founder change under inheritance minus that same change under redraw, comparing only shared surviving worlds. It averaged **+0.2275** at low inertia (training seed range +0.2181 to +0.2410) and **+0.0620** at high inertia (+0.0546 to +0.0713). In both bodies the home gain exceeded the away gain for every trained hybrid. This supports body-specific adaptation of the inherited trait under the tested conditions.

The founder mean was 0.456. The heritable populations ended at 0.115 and 0.478 respectively. Mean absolute error can decrease even with little shift in the mean trait. At higher inertia, the average distance declined much more than the population mean shifted. The means do not exactly recover the physical coefficient. Resource depletion, restricted reach, competition, clipping, saturation and drift could all affect which placements reproduce successfully. These trials do not separate those forces.

## Methods and limits

- At tick zero every world contains 16 founders and has 32 slots. The material effects reverse every 200 ticks. Eligibility, contact mechanics and energy costs follow the [finite spatial assay](mosaic.md). Each death releases a slot. Newborns draw their genes from the same parent or the redraw law, and receive no private neural state. World batch seed 61231 was fixed across conditions. Parameter values were chosen after the spatial work, making this an exploratory follow-up.
- Each trait's error is the average absolute distance of individual trait values from the motor coefficient. A positive reduction means the population moved closer. The marker is unused by the body and brain. The same complete clonal genome passes to offspring, so linkage remains possible.
- Both common gardens run for 96 decisions with six individuals and no births or deaths. They have new surfaces from batch seed 70039 and a reversal at tick 48. Six genomes are drawn with replacement from each source world using matched sampling quantiles. Founders here are the entire starting cohort, including any that never reproduced. The final cohort includes all living ages. Each side starts with identical physical positions and energy. Only the receptor scalar is expressed. Fitness in a common garden is measured by mean net benefit, not descendant count.
- The effect of retention and mutation is estimated jointly. The experiment does not measure the separate contribution of mutation, long-term diversification, recombination or the capacity of a new genotype to invade a resident population. The neutral marker can hitchhike. Five brain seeds applied to shared world seeds are insufficient to infer a universal fitness landscape.

## Reproduce

```bash
mkdir -p runs/inheritance
python -m alife.experiments.inheritance --device cuda --out runs/inheritance/limited.json
python -m alife.experiments.inheritance --device cuda --regrowth 0.25 --out runs/inheritance/rich.json
python tools/inheritance_report.py runs/inheritance
python -m unittest tests.test_inheritance tests.test_evaluation
```

The CPU path also works with the device flag omitted. The [limited](../results/inheritance/limited.json) and [rich](../results/inheritance/rich.json) data include demographic ledgers for every world, censuses every 100 ticks, paired world IDs and transplant outcomes. Run `python tools/inheritance_report.py` to recompute the contrasts on these files. See the [source](../alife/experiments/inheritance.py) for the two inheritance laws and the explicit reset boundary.

---

**Related experiment** · [Can the same brain work in another body?](mosaic.md)
