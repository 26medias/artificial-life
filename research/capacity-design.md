# Is it worth feeding a larger memory?

[Artificial Life](../README.md) · [Plan 11 in the research log](README.md#11--is-memory-worth-the-energy-it-costs) · [Glossary of evolution](../GLOSSARY.md#evolution) · [Read the results](capacity.md)

> More room for memories may help an animal avoid a second injury. In this world keeping each extra record also uses energy that could support a child. We let the size of the memory pass from parent to offspring.

An organism enters a replenishing habitat with a brain trained in a different world. Its offspring have fresh memories, the same neural weights and a heritable limit on the number of associations they can retain. Does competition favor paying for more entries when the consequences of contacting a material can be predicted?

[Digital evolution has been used to investigate the origin of associative learning](https://pubmed.ncbi.nlm.nih.gov/31868538/). Here we supply the learning machinery and ask how much of one component persists. Its ability to work in the first place depends on [prior training](approach-design.md).

## Transfer and physical assumptions

Keep the five final balanced hybrid controllers fixed. Each receives the same optical, tactile and internal measurements as during training. Each now encounters other visible bodies, a larger number of drifting surfaces, competition, finite energy, birth and death. There are no aimed releases. A neighbor may occlude any other surface. The controller sees its own fatigue, effort through velocity, contact spectra and counts of gains and injuries. The controller receives no lineage labels, coordinates, material identities, resource inventory, health total, energy total, other individuals' mental states or selection score. It can use the consequences of contact on its next step if it survives.

- A periodic square of side four contains 40 material slots. Each active disc of radius 0.115 travels at a constant speed drawn uniformly from 0.075 to 0.135 with a random heading. Disc and body spectra follow the same unit-vector law, with a fresh shared coating for the bodies of a population. Only discs receive independent optical noise with standard deviation 0.035. Standard bodies have radius 0.085, speed 0.065 and a 32-ray eye with range 1.35. Their movements can overlap each other.
- The first intersection along a pair of continuous paths determines who receives the disc. Ties use a random draw. Each disc can yield one outcome. Multiple simultaneous contacts add their gains and injuries but supply a single mean tactile spectrum. Unused discs expire with probability 0.0125 per tick. Empty slots attempt a fresh random release with probability 0.04. Reject candidates already overlapping a surviving body. Births settle after this check. A newborn can start in contact.
- In **stable** worlds, exactly two of four material spectra yield energy, the others cause injury. Assignments and spectra persist across generations. In **random** worlds, each new disc independently draws its effect with equal probability, regardless of spectrum. Both laws use the same exogenous draws. Actual paths, consumption and availability can diverge.
- Each gain provides one energy unit. The body expends 0.008 per tick, 0.004 per movement and 0.0008 per expressed memory entry per tick even when empty. Energy caps at six. Health starts at 5.5 and recovers 0.026 up to that limit before each tick's injuries. Each injury removes one health unit. Exhausting either stock or reaching 250 ticks ends a life.
- Nine founders start with two energy units each. At age 25 or later, a survivor with at least four units can reproduce. A successful parent transfers two to a newborn placed 0.3 away in a random direction. Excess requests compete by lottery for a total population capacity of 18. There are no replacement founders or interventions to prevent extinction.

## What can evolve?

Each world starts with one individual of every capacity from zero to eight in random order. A second independent permutation supplies a neutral marker. On birth each count has probability 0.1 each of moving up or down by one, clamped at the endpoints. Population membership, lineage and the marker cannot enter the movement decision. Capacity changes the number of available records after each write and before retrieval. Limiting the dictionary clears inaccessible payloads and occupancy. Working memory, endocrine state and private fast weights still operate at capacity zero. All capacities allocate the same tensor shapes on the computer. The maintenance fee is a simulated cost.

Use the same 128 world draws (seed 609619) for each of the five policies and two laws. Observe 2,100 ticks. Record every 100 ticks, keeping per-world distributions, survival, generation depth, active entries and founder lineages. Compare four conditions.

| Condition | Newborn capacity | Entry cost | Recall |
|---|---|---:|---|
| Inherited | Parent plus mutation | 0.0008 | Available |
| Redrawn | Uniform from zero to eight | 0.0008 | Available |
| Free | Parent plus mutation | 0 | Available |
| Blocked | Parent plus mutation | 0.0008 | Suppressed before policy input |

The redrawn control also redraws its neutral marker. The blocked controller still writes records and uses its other learning systems. All conditions use only individual birth and survival in the world. There is no optimizer updating weights or selecting groups at this stage.

**Primary comparison.** Estimate the difference in final mean inherited capacity between stable and random conditions, weighting each surviving world equally and averaging across training seeds. The prediction is a positive difference. Also report change from four in each law. A relative advantage can coexist with a decrease in both. Examine the same contrast for the neutral marker, the other three conditions and pairs with both populations alive. Show extinction and an all-world measure of surviving entries per original founder. Extinct worlds have zero total entries and no mean capacity.

### Accounting

For an inherited count with old living mean m and new population size N, its change in mean is exactly the sum of three terms when N is positive.

1. Sum the differences between successful parents and m, divided by N.
2. Subtract the sum of differences between dying individuals and m, divided by N.
3. Add the difference between the total newborn count of the trait and the total in accepted parents, divided by N.

Sum these over ticks and check the identity separately for each surviving world. This is a [Price equation](https://onlinelibrary.wiley.com/doi/full/10.1111/j.1420-9101.2012.02498.x) accounting for overlapping generations. Chance reproductive success and hitchhiking can contribute to the first two terms. The third includes boundary effects of mutation or redraw. None alone establishes causation.

## Individual intervention

In a separate common environment, vary the focal founder's capacity from zero to eight among eight founders at capacity four. Disable mutation, keep the fee, and follow its lineage for 200 ticks. Use 512 fresh worlds per fit and law with seed 619733. Pair initial positions, materials and random streams across doses. Count all living members of its lineage including the original if alive. The primary comparison is four versus zero entries. Report all nine levels. Track lifetime exposure, gains, injuries and reproduction of the original separately. This is short-term establishment at a specific starting frequency. It cannot establish the long-term evolutionary optimum.

## Calibration and limitations

Before this comparison, fixed-capacity CPU pilots with policy 503 and seed 99193 exposed early extinction. With 32 surface slots, basal cost 0.017, health 3.5 and recovery 0.018, six of eight random worlds were empty by tick 600. Three lower-demand settings still lost four to seven of 16 by tick 1,500. The chosen budget kept all 24 stable and 22 of 24 random worlds occupied by tick 2,100 in a separate batch of the calibration stream. A short CUDA engineering check used seeds 111115 and 22222. These runs are excluded. The main study varies neither the body size nor the number of possible materials. This is a designed selection pressure with limited parental contributions and no recombination.

```bash
python -m alife.experiments.capacity --device cuda --policies results/navigation/policies
```

## Follow-up on drift and shared ancestry

The final paired difference in inherited capacity was 1.881 entries. The neutral marker also moved, by .364. These numbers prompted a conditional check. All five control policies share the same 128 world seeds, founder permutations and mutation streams, and many worlds finish with just one founder represented. Treating the 629 surviving pairs as independent could exaggerate precision.

For the paid inherited condition, use two complementary diagnostics.

- Reflect all neutral marker values from *m* to *8 − m* with probability one half per world index. Use one decision per index across all five policies and both laws. A reflection also reverses the sign of every marker mutation, including outward steps that get clamped. The neutral marker never changes a birth or a movement. Under symmetric mutations and random labels these are equally likely orientations for a fixed history. Compare the observed absolute marker difference with the distribution after reflection. The test conditions on magnitudes and therefore only addresses the alignment of signs. Reflection would change the course of an ecology for a trait used by the policy. Do not apply this argument to capacity.
- Reconstruct the final mean of the **original founder values** using the final number of descendants of each founder. Compare this with the final expressed values, which include mutation. Permute the nine original values independently for each world index, retaining a common permutation across fits and laws. This gives a reference for a randomly assigned immutable label on the same family trees. The comparison can reveal a chance association with large families. It does not simulate changing founders' actual capacities.

Use 131,072 draws and seed 882169. Report the empirical central 95% range, a two-sided tail fraction with the plus-one correction, and the observed difference. For sampling uncertainty in the actual capacity contrast resample the 128 world indices jointly across fits and laws, retaining only extant pairs within each fit. Use 16,384 draws. This describes new worlds for these fixed policies. It cannot account for uncertainty from fitting new policies. Report heterogeneity across fits separately.

The neutral marker was unusual even under the conditional checks. The reflection tail fraction was .0126, and the permutation tail fraction for its original founder labels was .0213. Repeat the paid inherited comparison in **512 fresh worlds** per policy, seed 893933, with the same five frozen controllers. Inspect both laws and both traits regardless of outcome. Estimate the same final paired differences, world resampling intervals and founder contributions separately. Expect a positive capacity gap. The direction of a neutral difference should be unstable across new draws, with an expected value of zero. Reusing the policy fits isolates uncertainty from the ecology. This repeat does not give another five independent fits.

```bash
python -m alife.experiments.capacity --device cuda --policies results/navigation/policies --modes inherited --no-gardens --worlds 512 --ecology-seed 893933 --out runs/replication/raw
python -m tools.founder_effects --root runs/replication --write
```
