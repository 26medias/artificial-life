# Can a population evolve a way of moving through its own births and deaths?

[Artificial Life](../README.md) · [Plan 74 in the research log](README.md#74--do-the-families-that-survive-longest-flock-more) · [Glossary of evolution](../GLOSSARY.md#evolution) · [Read the results](turnover.md)

> When a whole group shares a brain, every swimmer has the same steering habits. Here each founder starts with its own network and passes a slightly altered copy to its children. We compare descendants with other families that have the same mix of sizes.

A [group search](pressures-design.md) can test each steering network in a group where everyone uses it. In the [mixed population](mixed-travel-design.md) each individual pays for offspring, but whole steering networks have already undergone group selection. We want to start each small body with **independent random synapses** instead. Can lineages persist and acquire a shared way of traveling without anyone ranking controllers?

## Find a viable starting environment

At the original cost of .045 per tick, most random bodies in earlier short trials died before they could raise a family. In the first seven group searches, unselected controllers averaged about .031 units of food per post-movement tick alive, including the last meal. Those trials used a single controller for every body and had no births. They do not establish the viability of a heterogeneous population.

Use the [short-range hunter and life cycle](mixed-travel-design.md) with lethal contact. Test costs .045, .036, .030, .024, .018 and .012 per decision. Use the first hunter, 64 independent worlds at each cost, the same physical starts, initial synapses and random streams across costs, seed 183001. Follow all worlds for 2,048 decisions including empty worlds. Show occupancy and births through time. Pick the **highest** cost at which at least half of worlds are occupied at the end and median cumulative births across all starting worlds reach 56, four times the initial number of individuals. Use the midpoint of the two central observations in calculating the median. If none meet both conditions, report that outcome before revising the habitat. Do not use movement, relatedness or gene measurements to pick a cost. Keep this calibration separate from later tests.

## Allow real lineages

Fourteen small founders have capacity for 24 living individuals in a periodic square. Each has 24 directional optical measurements and 24 local measurements of stock and access. The reflection-symmetric steering network sums votes across bearings. Its architecture, speed, turning limit, metabolic budget, reproduction rules and receptors are designed. The pursuing body uses a neural policy fitted previously. No controller gets a family label, survival score, target position, neighbor list or group statistics.

Each small founder starts with 50 independent normal weights of standard deviation .55 centered on zero. When a birth succeeds the parent's reserves pay the entire endowment of 1.28. A child receives its parent's steering weights. Each value independently has probability 1/50 of an additive normal perturbation with standard deviation .18. Limit initial and inherited values to ±4. Newborns start near the parent with an independent heading and life span. There are no outside immigrants, replacements for lost worlds, fitness weights, individual learning or group selection. Other bodies are moving, competing, feeding and dying throughout each birth.

The calibration tests whether enough births can occur for an inheritance experiment. It cannot establish evolution of coordinated travel. Specify comparisons of inheritance, movement and persistence separately before those tests.

## Calibration result

Across the six costs the [number of occupied worlds](../results/turnover/calibration/) at the end was 0, 0, 0, 7, 40 and 64. Median births were 0, 0, 1, 4.5, 206 and 225. The rule picks **.018**. The 40 surviving populations at this cost all filled the available space at the last checkpoint. This leaves room for an explanation based on crowding. We therefore measure the movement of descendants again in a fresh habitat with the same group size for everybody.

## Compare the descendants

We recorded this part after calibration and before the longer runs. The [survival searches](pressures-design.md) produced an important control. Simply giving many bodies the same unselected controller can sometimes produce close travel. One family can come to dominate a small population even by chance. Compare descendants with a group that has **exactly the same family composition** but a new, randomly drawn steering network for each founder family. Random families offer a common reference across inheritance treatments. They cannot match every detail of relatedness within a family following mutation.

### Continuous histories

Match each of the eight short-range hunters, in the same order as the earlier searches, with 128 new worlds. Seeds 183101 through 183108 specify the starting scene and population. Run 8,192 steps without resets. All worlds stay in the sample. Record cumulative time lived, births, deaths by cause, eligibility to reproduce, surviving lineages, generations, energy and the state of the ground after 256, 512, 1,024, 2,048, 4,096 and 8,192 steps. Include the [local proximity and agreement measures](mixed-travel-design.md) for the changing population. Archive living steering weights and family identities at the endpoint as well as original founder weights.

Use identical starts and named streams of random draws across these conditions. Draw 32 steps at a time using the starting seed times 2³² plus the number of completed steps. Clock time, step count, population state and resource fields continue across blocks.

| Treatment | Newborn weights | Small bodies see peers | Contact with hunter |
|---|---|---|---|
| Mutable | Copy with point mutations | Yes | Lethal |
| Standing | Copy exactly | Yes | Lethal |
| Redraw | Independent new network | Yes | Lethal |
| Masked | Copy with point mutations | No | Lethal |
| Harmless | Copy with point mutations | Yes | Harmless |

The blank peer image in the masked condition preserves occlusion. The harmless hunter still steers and goes through contact and recovery. Each descendant can feed on changing ground and can starve. Use reserved seeds outside these ranges for execution checks.

### Test at fixed density on new ground

For each occupied world randomly permute its survivors and take the first 14. If fewer remain, cycle through that order. Copy their steering weights to 14 newborn bodies without additional mutation. Use fresh starts, disturbances and surfaces in four replicate trials per world, shared across treatments and comparisons. Use 183301–183308 for sample order and reference networks and 183401–183408 for physical starts and motor disturbances. Empty worlds have no descendants and enter paired contrasts as zero. They cannot be repopulated in the original runs.

Give each sample four counterparts on the same starts.

- **Random families.** Replace the weights with the same new unselected network for all representatives of each family, chosen independently between families.
- **Ancestral families.** Use the actual founding network of each represented family, again preserving counts.
- **Starting population.** Use all 14 different networks that founded this world, once each.
- **Peer mask.** Test the sampled descendants with peer rays blanked. For descendants already selected with blank rays, restore the ordinary rays instead. Use the optics from selection in the other tests.

Run the [original movement test](pressures-design.md) for 192 steps with no hunter or deaths. Use the last 96 steps to measure simultaneous alignment above .90, mean nearest distance below .35 and steady translation above .80 over 16 steps. Also measure each component, persistence and connectivity. Separately run a 192-step survival test with the matched hunter, starvation, lethal contact and no births. Use the same .018 cost and eight contact corrections in both tests.

**Primary contrast.** In the mutable treatment, subtract the fraction of measured time in close travel for the random families from that of their paired descendants. Average trials within worlds, include zero differences for extinctions and weight starting worlds equally. Report results restricted to surviving worlds alongside this all-starts measure. Use the same restriction on both sides of every comparison.

Compare the change against standing, redraw, masked and harmless trajectories. Compare with the actual ancestral families to separate shifts in starting family frequencies from changes within those families. In the standing treatment descendants and ancestral copies must agree exactly. Report time alive separately. Inheritance can affect survival and movement through many channels. A difference in these tests does not show that close travel itself caused reproductive success.

Report the first hunter separately because it was used in calibration. Give equal weight to each of the seven other hunters. Use descriptive 95% pointwise intervals from 32,768 paired resamples of whole hunter blocks with seed 183201. Report the number of worlds available for conditional estimates. If any treatment loses all worlds within a block, omit its pooled conditional comparison and retain the all-starts estimate.
