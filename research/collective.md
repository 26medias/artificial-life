# Can coordinated movement be discovered under survival pressure?

[Artificial Life](../README.md) · [Plan 06 in the research log](README.md#06--is-coordinated-movement-a-survival-strategy) · [Glossary of evolution](../GLOSSARY.md#evolution) · [Read the results](coordination.md)

> A school can look organized because everyone is fleeing the same hunter. We give simulated animals local senses and select groups by survival. Then we can remove the hunter, watch the space between animals and check which way each one is going.

[Inspect paired trajectories](https://26medias.github.io/artificial-life/inspect.html) · [Movement results](coordination.md) · [Reproduction commands](#reproduce-the-searches-and-evaluations)

## Questions and scope

Would local sensors and selection for survival suffice to produce coordinated motion? Does such motion help groups survive, or could both survival and apparent coordination follow from another mechanism? We distinguish spatial aggregation (individuals are close) from alignment (they travel in similar directions). A pattern of alignment by itself is insufficient to demonstrate a survival strategy.

The motivation includes [Olson et al. on predator confusion and swarming](https://arxiv.org/abs/1209.3330) and [an experiment on selection for coordination in virtual prey](https://pubmed.ncbi.nlm.nih.gov/22903520/). Here the entire system is simulated. We will test a distinct implementation, with an explicit distinction between grouping and directional agreement.

## Plan before running

Use mobile bodies on a periodic plane. The starting positions and orientations are independent, with no walls, flow, resources, migration direction or signal beacon. Every organism samples its surroundings through an occluded panorama. Material, depth, bearing and motion may be observable. The subject receives no social role, neighbor list, centroid, global heading or distance to a named danger. Its motor can turn while it continues moving.

Use a shared local neural controller with reflection symmetry. Evolution searches the neural weights. The fitness of a clonal group is time survived under attack. Neither heading, speed agreement, separation nor proximity earns a reward. This is artificial selection on group performance. It does not show that an individual with the strategy could invade an unrelated population.

Compare two pressures. In the first, the attacker can strike even in a dense group. In the second, multiple nearby bodies can interfere with target acquisition. This second mechanism intentionally makes some spatial configurations safer. It supplies a possible reason to aggregate, without specifying a steering rule. The agent does not receive a label for the acquisition process.

## Controls and interpretation

- Evaluate on fresh initial conditions. Reserve independent training seeds and record unsuccessful runs. Include unselected neural weights and a straight-motion reference.
- Measure survival separately from aggregation and motion. Use mean living time, nearest-neighbor distance, local heading agreement and global polarization. Compare local agreement with the mean across all pairs in the same world to expose a shared directional cause.
- Measure movement with nobody removed. Repeat without any external moving hazard so shared escape responses cannot explain a persistent coordinated group. Use a fixed census in both assays. Under lethal pursuit, conditioning on survivors could create an apparent behavioral change.
- Make other group members visually transparent to the subjects. Keep the attacker's view and the actual bodies unchanged. In another intervention, disrupt observed peer velocity while preserving physical motion. Compare the same trained weights and initial conditions.
- Treat aggregation without heading agreement as a distinct solution. A controller that exhibits both in a hazard-free assay still needs evidence that social information contributes to survival. A change after a sensory intervention can reveal information use but may also reflect unfamiliar sensory statistics. No single test establishes causation for all mechanisms.

## Fixed search protocol

Arenas have side length 4 and 14 subjects of radius 0.082 moving 0.065 units per tick. There are 24 visual rays reaching 1.65 units. A six-feature, five-hidden-unit tanh network is applied to each occupied ray. Its inputs are proximity, a material measurement, two bearing components and two relative velocity components. Evaluating it on mirrored input and subtracting enforces reflection symmetry. The final turn is bounded at 0.44 radians plus independent Gaussian noise of standard deviation 0.065. With no visible surfaces the motor goes straight apart from noise. A single simultaneous overlap correction displaces bodies but leaves headings unchanged. No body uses memory in this experiment.

The moving hazard turns at most 0.52 radians per tick toward the nearest center within 1.85 units, with Gaussian heading noise of standard deviation 0.04. It advances 0.105 units. A contact within 0.201 triggers one strike at the closest body, followed by six ticks of recovery. Direct strikes always succeed. In the interference condition, each additional center within distance 0.72 and a forward half-angle of 1.15 radians adds one to the denominator of strike success probability, starting at one. This is a stipulated interference model. It counts nearby centers even if an opaque surface would hide them from a ray. It does not model a predator learning visual tracking.

Use diagonal Gaussian cross-entropy search for 80 generations. Each generation tests 96 controllers against six shared random initializations and fresh noise, for 128 ticks. Select 16 by the mean fraction alive after each tick, averaged over time and trials. Move the search mean and standard deviation 35% toward the elite statistics, starting at zero mean and standard deviation 0.55 with a floor of 0.09. Evaluate the final mean, without selecting a favorable checkpoint by group metrics. The five independent seeds are 3001, 3011, 3023, 3037 and 3041. Include an independent search with peer visibility removed during training. Equal search budgets distinguish acute sensory disruption from what a controller can learn without seeing peers.

## Evaluation details

Use unseen batch seed 90173 with 256 worlds per fitted policy, 192 ticks each. In the two fixed-census assays, discard the first 96 ticks. Sample geometry every six ticks thereafter. Use the body propulsion vector for orientation. Contact correction moves overlapping discs apart without changing propulsion. Report the following separately.

- **Polarization** is the magnitude of the mean unit heading. **Translation** is the magnitude after averaging unit headings across both bodies and time. Circular collective motion can be polarized in the short term but translate little.
- **Nearest distance** averages distance to the closest other body. **Largest component** uses transitive connectivity of bodies less than 0.65 apart and reports a fraction of the cohort.
- **Local agreement** averages the dot product of unit headings over pairs within 0.65. **Local excess** subtracts the expected value under shuffling the same headings among the positions at that instant. It can be small even during strong global coordination if almost all bodies agree. Weight observations within a world by the number of contributing pairs. Exclude worlds with no contributing pairs from these two means.
- **Survival** is the fraction alive, averaged over all post-action censuses. Also report the terminal fraction, strikes attempted and successful captures. Test the selected controller with the other attack rule to expose dependence on that rule.

The primary contrasts are with transparent peers at test time and with independent optimization under transparent peers. Also compare scrambled peer velocity, zero displayed peer velocity, indistinguishable materials, unselected initial weights, matched random parent selection and constant propulsion without sensory steering. Keep all five optimization seeds. The pressure and sensory conditions are paired by initial worlds. Variation across seeds and the directions of the differences are more informative here than treating all agents and frames as independent replications.

## Follow-up plan after the first small CPU test

An early 64-world check on seed 3001 suggested two distinct outcomes. Direct pressure produced aligned translation with **greater** spacing than the no-peer control. The interference policy clustered tightly with weak heading agreement. Some nearest distances fell below one body diameter, which the one-pass collision approximation permits. These observations motivate exploratory tests. They are separate from the fixed primary comparison.

1. Compare the selected policies with a sample of 256 random neural controllers drawn from the initial distribution. Estimate the range of aggregation and alignment the architecture can produce without selection. Keep every sampled policy.
2. Vary the arena size and density without a hazard. Measure how much agreement remains local when fewer individuals can see each other. Increase the number of simultaneous overlap corrections from one to eight, then remove physical separation altogether as a sensitivity check. Report residual penetration explicitly.
3. Place selected and independently optimized peer-blind bodies in the same arena. Test rare, equally frequent and common social types with the same physical appearance. A positive group survival difference need not imply an advantage to a rare individual. These static frequency comparisons cannot establish full evolutionary stability.

A further control addresses a confound in the transparent-peer condition. Removing a surface also reveals a hazard that was behind it. A second intervention masks rays occupied by peers **after** the nearest intersection has been resolved. The subject sees empty rays there. A hidden hazard stays hidden. Include both a test-time mask and a full independent optimization under this mask. This follow-up was specified after the first pilot. It does not change the original controllers.

## Reproduce the searches and evaluations

From the repository root use [the framework setup](../FRAMEWORK.md). Training is headless. The first search command runs the two primary visibility conditions. The second runs the occlusion follow-up under the same seeds. Use CUDA to match the reference distributions. CPU experiments can use much smaller search budgets, with different random sequences.

```bash
python -m unittest tests.test_pursuit tests.test_movement tests.test_mixture
python -m alife.experiments.collective --device cuda --eyes intact transparent
python -m alife.experiments.collective --device cuda --eyes occluded
python -m alife.experiments.group_tests --device cuda --occlusion
python -m alife.experiments.group_robustness prior --device cuda
python -m alife.experiments.group_robustness scale --device cuda
python -m alife.experiments.group_mixture --device cuda --occlusion
python -m alife.experiments.frequency --device cuda
python -m examples.record_movement --root runs/collective
python -m alife.experiments.group_tests --device cpu --worlds 64 --test-seed 130711 --occlusion --out runs/group-cpu
```

The search saves controller parameters and training curves in `runs/collective/`. The evaluation writes a summary and compressed JSON world records to `runs/group-tests/`. The sensitivity outputs are `runs/group-prior.json`, `runs/group-scale.json` and `runs/group-mixture.json`. See the [pursuit environment](../alife/habitats/pursuit.py), [local neural mapping](../alife/neural/steering.py), [population search](../alife/experiments/collective.py) and [movement measures](../alife/analysis/movement.py).

## Follow-up on rare phenotypes

The three initial mixture ratios compare two phenotypes inside the **same** mixed group. That asks about relative survival in that group. A rare phenotype's prospects in a large population also depend on residents in all the other groups. To test this distinction, enumerate all 15 possible group compositions on a new batch seed, including the two pure endpoints, for both independently optimized peer-blind controls. Compare one focal type with the alternative faced with the same number of peer-visible group mates.

Consider a deliberately simple hypothetical inheritance law. Let a phenotype's expected number of descendants be proportional to its mean fraction of time alive. Groups form by random mixing, or an explicit fraction of groups are clonal. Estimate the expected difference in reproductive weight over population frequencies from the measured composition table. This is a projection of fixed phenotypes under a stipulated mixing and reproductive process. We do not evolve new neural weights in this calculation. The result can distinguish a rare phenotype's expected direction of change from clonal group performance. It cannot establish invasion under arbitrary ecological reproduction.

In 384 worlds, the single-focal-subject contrast for direct strikes had simulation standard errors around 0.02, close to the observed effects themselves. Repeat the direct-strike endpoints in eight additional batches of 1,024 worlds. Compare exactly the same focal slot with either phenotype in each pair of worlds. Use seeds 167347 through 167354 for both rare and common peer vision. Average paired differences across training seeds **within each world** before estimating the standard error across worlds. This error describes the sampling of worlds for the fixed set of fitted policies. Also show variation across the five training seeds.

```bash
python -m alife.experiments.rare --device cuda
```
