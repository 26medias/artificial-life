# Coordinated travel and tight grouping separated under selection

[Artificial Life](../README.md) · [Study 06 in the research log](README.md#06--is-coordinated-movement-a-survival-strategy) · [Glossary of evolution](../GLOSSARY.md#evolution)

> A school can look organized because everyone is fleeing the same hunter. We give simulated animals local senses and select groups by survival. Then we can remove the hunter, watch the space between animals and check which way each one is going.

[Paired recordings](https://26medias.github.io/artificial-life/inspect.html) · [Experimental design](collective.md) · [Evaluation data](../results/collective/evaluation/) · [Search histories](../results/collective/search/)

**Selection for time alive favored groups that traveled in the same direction under direct attack. The evidence for tightly packed, aligned flocking is weaker.** All five direct-strike searches produced coordinated motion with increased spacing. All five searches where other bodies could interfere with a strike produced close aggregation with little alignment. The tightly aggregated controllers lost to an independently optimized peer-blind baseline. A striking pattern is not sufficient evidence for a survival advantage.

These are clonal selection experiments. Each group shares the same 40 neural parameters. A search updates the distribution of those parameters between generations. No individual learns during a trial. The controller has no rules for aligning, aggregating or splitting up. It does have reflection symmetry, local vision of movement, constant forward propulsion and a straight-ahead default in the absence of a visible surface. The hazard and its targeting limitations are programmed. The outcome used to select parents is the mean fraction of time alive.

![The spontaneous movement patterns of unselected and selected controllers, and their differences in time alive under interventions](../results/collective/alignment.png)

## What did the groups do?

For each fit, use 256 paired worlds. A fresh world contains 14 individuals with independent random positions and headings on a periodic plane. Omit the attacker in the first assay. In the second, pursue bodies without removing them. This keeps group size fixed so a high score cannot simply reflect which individuals survived. Measure geometry and motion in the last half of 192 ticks.

| Selection and test | Polarization | Sustained translation | Nearest distance | Nearest heading agreement | Largest connected fraction |
|---|---:|---:|---:|---:|---:|
| Direct, no attack | .942 | .916 | .813 | .892 | .107 |
| Interference, no attack | .121 | .024 | .149 | −.219 | .814 |
| Peers hidden, no attack | .227 | .219 | .539 | −.011 | .306 |
| Direct, peers' displayed velocities randomized | .251 | .147 | .678 | .009 | .184 |
| Interference, peers' displayed velocities randomized | .175 | .049 | .138 | −.038 | .875 |
| Direct, nonlethal pursuit | .515 | .321 | .667 | .502 | .219 |
| Interference, nonlethal pursuit | .147 | .027 | .154 | −.186 | .825 |

Polarization measures instantaneous agreement. Translation measures how much of that agreement persists over time. Both are magnitudes of averages of unit heading vectors. The definition of a connected group uses a neighborhood threshold of 0.65, smaller than the optical range of 1.65. Increasing the threshold could put more dispersed bodies in the same connected group. The raw distance metric avoids this particular choice.

Without a hazard, polarization ranged from 0.926 to 0.970 across direct-strike fits and from 0.120 to 0.123 for interference fits. Direct-strike bodies maintained nearly the same heading globally and avoided close proximity. They averaged just 0.092 neighbors closer than 0.65. Among worlds with any such pairs, local agreement exceeded a shuffle of the same headings across positions by only 0.015. During pursuit local excess increased to 0.280 as global agreement weakened. No-pursuit local scores are conditional on at least one pair, covering 93.1% of the direct worlds on average.

### How much of the movement is already possible without training?

In an [exploratory sample of 256 unselected networks](../results/collective/prior.json), 76 averaged polarization over 0.90 and 26 of those also had a mean nearest distance below 0.35. These are descriptive cutoffs chosen after inspecting the data. Each network in this comparison used only eight shared initial worlds. This is a measure of the architectural bias and a noisy distribution, not an estimate of the probability of discovering a successful strategy in arbitrary networks. The strong response to selection is which parts of that range repeatedly survived the search and how they performed on separate tests.

## Did peer information improve survival?

The lethal assay uses normalized living time. One individual living all 192 ticks contributes 1. An individual removed on the first tick contributes 0. The table averages the five independent search seeds. Worlds are paired across interventions and shared across fits.

| Condition | Direct strikes | Interference |
|---|---:|---:|
| Selected, intact view | .6394 | .6111 |
| Hide peers and reveal the background | .5818 | .5203 |
| Hide peer signals but retain their occlusion | .5542 | .5348 |
| Display random peer velocities | .6158 | .6306 |
| Display stationary peers | .6192 | .6253 |
| Equalize hazard and peer reflectance | .5633 | .6047 |
| Independently optimized with transparent peers | .6223 | .6477 |
| Independently optimized with masked peer signals | .5960 | .6298 |
| Matched search with random parent selection | .3609 | .5289 |
| Straight propulsion with motor noise | .3933 | .4741 |

Under direct strikes, the intact controller beat its transparent-peer version by 0.0576, equivalent to 11.1 extra ticks alive per individual. But a controller optimized from the outset without peer visibility did much better than that acute intervention. The intact advantage over this stronger baseline fell to **0.0172**, or **3.3 ticks**. The paired difference was positive for every training seed, ranging from 0.0123 to 0.0238. Scrambling displayed peer velocity cost 0.0237, or 4.5 ticks. The intervention changes other aspects of the sensory distribution, so the difference cannot be entirely attributed to heading agreement.

Under interference, removing peer visibility at test time also hurt. Yet optimizing without peer visibility **beat** the intact controller by 0.0367, about seven ticks, and disrupting perceived velocity also improved survival. Optimization can find a locally effective strategy while missing a better one. When tested under the opposite pressure, the direct controller scored 0.6553 with interference. The interference controller scored just 0.3718 under direct strikes. The attack rule, controller family and search procedure all matter.

## How sensitive are the patterns to the physics?

A separate [scale and contact test](../results/collective/scale.json) used 64 worlds, 384 ticks and a new seed. These are movement results in the absence of an attacker.

| Arena | Direct polarization | Direct, transparent | Interference polarization | Interference nearest distance |
|---|---:|---:|---:|---:|
| 14 individuals, side 4 | .943 | .249 | .120 | .145 |
| 14 individuals, side 8 | .545 | .249 | .130 | .193 |
| 56 individuals, side 8 | .925 | .121 | .060 | .145 |
| 28 individuals, side 4 | .956 | .172 | .082 | .132 |

The direct pattern persists at four times the population and area. Decreasing density reduces the degree of coordination. At matched density in the larger arena, randomizing perceived peer velocities reduces direct polarization to 0.126. This suggests that the local motion signal matters even when the group is spread over a larger area. It does not establish scaling to arbitrarily large populations.

**Collision artifact.** A disc diameter is 0.164. A single overlap correction leaves bodies interpenetrating in tight clusters. In the interference condition 56.2% of individual observations in the longer assay have a nearest neighbor overlapping by more than 10% of a diameter. With eight simultaneous correction passes, that fraction drops to 0.2% and nearest distance rises to 0.168. Polarization remains low at 0.110. The tendency to cluster survives this control, while exact packing density is unreliable in the primary simulation. The direct controller has negligible overlap under either setting. The control changes evaluation physics without repeating selection under the harder solver.

## Could the same phenotype benefit an individual in a mixed group?

We combined bodies with peer vision and bodies independently optimized with transparent peers. Every body keeps the same physical appearance. Positions and assignments are randomized. This [mixed-cohort experiment](../results/collective/mixture.json) uses 384 worlds per fit. The entries below are **within-group differences** in normalized time alive, visible minus blind. The two phenotypes inside one group have slightly different sets of group mates.

| Pressure and blind comparator | 1 visible of 14 | 7 visible of 14 | 13 visible of 14 |
|---|---:|---:|---:|
| Direct, trained transparent | −.0440 | −.0274 | +.0048 |
| Direct, trained with occlusion retained | −.0151 | +.0194 | +.0560 |
| Direct, visibility suppressed after training | +.0434 | +.0441 | +.0485 |
| Interference, trained transparent | −.4085 | −.4097 | −.3121 |
| Interference, trained with occlusion retained | −.3786 | −.3817 | −.3031 |
| Interference, visibility suppressed after training | −.0781 | +.1225 | +.1722 |

The choice of comparator changes even the sign of some conclusions. A strategy optimized for a clonal population can suffer a disadvantage among independently trained competitors. The response of the entire group to the focal phenotype is part of the environment. A within-group difference alone cannot predict the trajectory of a rare inherited variant.

### What changes when we compare like for like?

In a [second batch](../results/collective/frequency.json) of 384 worlds, we tested all 15 group compositions, including the two pure endpoints. For any count *k* of peer-visible neighbors, measure the average survival of a peer-visible individual in groups with *k + 1* such individuals total. Compare it with a blind individual's survival in groups with *k* such individuals total. Assignments are random. Adjacent compositions differ in the phenotype of exactly one individual in each world. Averaging every focal candidate of each type reduces noise.

To model random grouping at population frequency *p*, average these differences with binomial weights for 13 group mates. For clonal grouping, compare the two pure-group means. Numbers are the normalized time alive of peer-visible individuals minus that of the independently optimized comparator. The endpoint columns are limits as one type becomes rare.

| Pressure and comparator | Rare | 10% | 50% | 90% | Common | Clonal groups |
|---|---:|---:|---:|---:|---:|---:|
| Direct, transparent | −.0224 | −.0306 | −.0273 | +.0006 | +.0078 | +.0143 |
| Direct, masked | +.0253 | +.0214 | +.0193 | +.0466 | +.0602 | +.0448 |
| Interference, transparent | −.3849 | −.3927 | −.3882 | −.3183 | −.2944 | −.0362 |
| Interference, masked | −.3574 | −.3684 | −.3637 | −.3002 | −.2727 | −.0189 |

![Random mixing under two pressures and two visibility controls](../results/collective/frequency.png)

If offspring numbers were proportional to time alive and offspring inherited these fixed phenotypes, a starting frequency of 50% would change to 48.9% in one generation under direct strikes against the transparent-peer comparator. It would change to 50.8% against the masked comparator. These are projections averaged over the five fits. We did not simulate mating, density regulation, mutation or further evolution here.

The difference between these two controls matters. Transparent bodies let a subject see hazards behind a neighbor. Masked bodies can block a hazard without providing a signal about the blocker. The peer-visible controller may therefore lose a source of information relative to one control even as it gains access to social cues. The direct-strike differences close to the endpoints are small compared with the uncertainty across sampled worlds. A zero crossing in these curves is poor evidence for a stable threshold.

### Replicate the rare and common limits

We repeated the direct endpoints on [8,192 new worlds per fit](../results/collective/rare.json.gz). Each comparison changes just one focal individual between two otherwise identical starting worlds. At the rare endpoint all 13 others use the control. At the common endpoint all 13 have peer vision. The subject's location, motor noise and all other initial conditions are paired. The subsequent actions of others can change in response.

| Comparator | Peer vision | Intact | Control | Difference | World SE | Range over fits |
|---|---|---:|---:|---:|---:|---:|
| Transparent | Rare | .5840 | .6304 | −.0464 | .0024 | −.0521 to −.0409 |
| Transparent | Common | .6419 | .6337 | +.0082 | .0023 | −.0034 to +.0231 |
| Masked | Rare | .5932 | .5935 | −.0003 | .0025 | −.0059 to +.0052 |
| Masked | Common | .6419 | .5856 | +.0563 | .0024 | +.0432 to +.0712 |

**The apparent rare advantage against masked vision did not replicate.** A single peer-visible individual surrounded by masked individuals performed about the same as a masked individual in its place. Against transparent peers the rare disadvantage grew to 8.9 ticks. In a group of peer-visible neighbors, the advantage over masked vision was 10.8 ticks. The average advantage over transparent vision was only 1.6 ticks there and one fit had the opposite sign.

Each standard error uses one value per world after averaging the five paired fits in that world. It measures world sampling uncertainty for these policies. The range summarizes variation across optimizations. The larger endpoint study takes priority over the earlier endpoint estimates. We retain the original exploratory curves above, including the failed prediction, and do not infer a precise invasion threshold from them.

## Reproduction and checks

The [independent CPU evaluation](../results/collective/cpu/) repeats all ten fits on 64 fresh worlds per condition, with seed 130711. Mean direct and interference polarization are .940 and .121. Nearest distances are .812 and .151. Intact survival is .6326 and .6058 versus .6198 and .6465 for independent training with transparent peers. This checks the direction of the main results using a different random stream. Both evaluations use the same trained weights.

The [inspector](https://26medias.github.io/artificial-life/inspect.html) shows actual paired records from specific CPU initial conditions. Select a body to see its trajectory and motor request. The aggregate results above include all designated worlds. A chosen frame cannot establish a group effect.

Use the [full protocol](collective.md#reproduce-the-searches-and-evaluations) to rerun training and evaluation. To recompute the summaries from the published per-world files, check matched comparisons and regenerate both figures, run the following from the project root.

```bash
python -m tools.audit_collective
python -m tools.audit_collective results/collective/cpu
python -m unittest tests.test_frequency tests.test_mixture tests.test_recording
python -m pip install -r requirements-figures.txt
MPLBACKEND=Agg python tools/plot_collective.py
```

---

**Related experiment** · [What makes a flock form?](pressures.md)
