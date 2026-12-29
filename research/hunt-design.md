# Do groups travel together when both sides have to see to steer?

[Artificial Life](../README.md) · [Plan 42 in the research log](README.md#42--would-hunted-animals-stick-together-in-safety) · [Glossary of evolution](../GLOSSARY.md#evolution) · [Read the results](hunt.md)

> Both the hunter and the fourteen smaller animals in this world steer by sight. We first select the hunter, then let groups of prey face it. To call a group a flock, we want to see it stay close, agree on a direction and travel that way for a while.

Earlier [clonal searches](coordination.md) and [selection among individuals](dispersal.md) found widely spaced travelers under direct attacks. Some groups stayed close when neighbors could make attacks fail. The pursuer always had a programmed turn toward the nearest detectable body. Can a group find a survival advantage in **moving together at close range** against a pursuer with its own neural policy and an occluded image?

## Each body has its own eye

Use the same periodic square of side four. Fourteen smaller bodies have independent, uniformly drawn positions and headings. Each moves .065 per tick, turns by up to .44 radians plus motor noise with standard deviation .065, and has radius .082. Resolve overlaps among them with four simultaneous corrections. Their panoramic eyes cast 24 rays up to 1.65 units from their centers. The optical image reports proximity, material and relative motion at the nearest visible surface on each ray.

The single larger body moves .105 per tick with turn limit .52, noise .04 and radius .119. Its eye has the same 24 rays. Use two separate treatments with reach **.55** and **1.65**. This is the only change across treatments. Both sides have the same type of neural controller with 40 parameters, reflected motor contributions and forward propulsion in the absence of a visible surface. Reflections differ between the two sizes. The sensors cannot report identity, goals, distance to an unseen body or the overall state of the group. There is no shared attractor.

Both sides act on the previous snapshot. At the end of the tick, contact within the sum of the radii captures one individual, the closest in case of several simultaneous contacts. Then six full ticks without capture must pass. The larger body can cross other bodies. No probability of failure depends on crowding. There are no injuries, signals, resources, learning during an encounter or rewards for movement patterns.

## Two successive searches

Run eight independent searches per reach, paired by seeds 147011, 147023, 147031, 147047, 147053, 147071, 147083 and 147097. Use the earlier [search](../alife/experiments/collective.py) with 80 generations of 96 candidates and **eight** trials per candidate per generation. Start each search afresh from a centered Gaussian of standard deviation .55. Update the means and standard deviations toward the top 16 candidates with rate .35 and a floor of .09 on standard deviations. Use the center after the final update.

1. First evolve the larger body's policy to **minimize** mean post-step ticks alive among the 14 smaller bodies over 128 ticks. The smaller bodies in each arena share a fresh, random controller drawn from the initial distribution. Each candidate pursuer faces the same eight controllers, starting states and motor noise in that generation. Change these draws every generation.
2. Freeze that pursuer and evolve a common controller for each group of 14 to **maximize** the same survival measure. Start with new draws. Separately repeat this search masking signals from other small bodies after ray casting. They still obscure the larger body. The larger body always sees normally. Match random draws across sighted and masked searches.

These searches give every member of a group the same weights. They measure group performance under a single learned opponent. They cannot establish an individual advantage in an evolving population or robustness to coevolution.

## Define the movement before looking

Use 256 fresh arenas per fit, seed 148013, 192 ticks each. Measure group movement **without** the larger body. This keeps every body alive and removes common escape direction. Use the final 96 ticks.

- The primary movement measure is the fraction of those ticks at which **all three** conditions hold. The magnitude of the mean unit heading exceeds .90. Mean distance to the closest neighbor is below .35. The magnitude of the mean unit heading over the preceding 16 ticks including the current one exceeds .80. This requires sustained translation as well as agreement and proximity.
- Also measure the fraction of ticks that meet these conditions and have at least 75% of bodies in one connected component with edges shorter than .65. Report heading agreement, nearest distance, translation over all 96 ticks, connected fraction, actual overlap and nearest heading similarity separately. The two original thresholds were used descriptively in [the earlier work](dispersal.md). These cutoffs define one narrow form of collective travel.
- Compare to equally sampled controllers from the initial distribution and from a search giving random ranks to candidates, to a controller trained without visible peer signals, and to interventions on the sighted controller. Mask peer signals, or replace the displayed velocity of every peer with an independently drawn direction at the same speed on every tick. Keep physical positions unchanged at the point of intervention. Subsequent trajectories can change.

Use the same starts in separate lethal arenas to test survival for each of these groups. The primary survival comparison is against the **independently optimized masked** controller. Include a test against the next pursuer in seed order, wrapping from last to first, and compare its performance with a larger body that moves straight with motor noise. A learned pursuer could be poor at finding these groups. Report advantage of sighted groups in ticks per individual, separately for each reach.

Average within each fit first. Use 32,768 paired bootstrap draws over the eight fit indices with seed 148037 to describe variation. The neighboring pursuer comparisons share opponents with other tests. Treat them as descriptive. Test movement under twelve correction passes with fresh starts if the short-range pattern appears or appreciable overlap remains.

A movement pattern can be present in untrained networks, be common after selection or confer a competitive advantage. These are three different claims. Even if both primary outcomes improve, replacing visual input may affect many behaviors. It cannot establish that a particular geometry caused the change in survival.
