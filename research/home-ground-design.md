# Does an inherited response help a family compete on familiar ground?

[Artificial Life](../README.md) · [Plan 106 in the research log](README.md#106--does-an-inherited-response-help-a-family-compete-on-familiar-ground) · [Glossary of evolution](../GLOSSARY.md#evolution) · [Read the results](home-ground.md)

> Recognizing a food that helped your ancestors might matter most when you have to reach it before a rival does. We can change which materials cause injury and count how much time each family lives on the same ground.

In the [newborn experiment](disposition-design.md) the development population's inherited connections increased the rate of contact with **both** safe and harmful materials. Under forced approaches, vulnerable bodies made contact somewhat more often with the originally safe materials. Here a family must live on the resources it finds. Do the inherited connections confer a competitive advantage that depends on the local relationship between appearance and injury?

The plan follows development with one brain, 197011. The first follow-up's population counts were available when specifying it. The comparison uses no newborn assay decisions. It is a new test on the same evolved populations, with new motion, supplies, appearance noise and births.

## Rebuild a community from the same relatives

Take all 96 worlds for each of the eight policies, separately after stable and random effects during evolution. Use the bodies alive at step 2,048. Choose six donors uniformly with replacement in each occupied world. The same individual may supply multiple pairs. Use one new founder from each donor on each of two sides. These six pairs can have different weights. Each side can contain multiple relatives and all twelve bodies share one space.

- One side expresses the set of optical connections that affected the donor's movement.
- The other expresses a matrix of zeros, its paired silent copy, or the exact same connections as its counterpart. This last comparison is a control for position, labels and numerical asymmetry.

Nothing else differs between sides. All bodies start with the same energy and full integrity. Each has an empty contact memory and its own endocrine and sensory state. Keep the shared pretrained network and the ability to learn from encounters. Each successful parent pays for a child that inherits its exact connections. Turn off further mutation during these contests. The label used to count the two families enters neither light nor behavior.

Repeat every contest with the founding positions of the two sides exchanged. Reverse the six pairs as a block so paired founders keep their index within a side. Use the same initial physical scenes and future random draws by step and slot. An unused slot can later house a child of either side. Once a trajectory changes, a given draw need no longer reach the same individual. For the identical comparison require all counts for the two sides to exchange exactly. No source that went extinct can supply a new pair.

## Change the world around the body

Keep the [shared nursery](../alife/habitats/nursery.py) from the previous experiment. Use 144 surface slots, a birth threshold of 18, room for 16 bodies, and the same drifting, replenishment, age, energetic and injury rules. Test for 512 steps with observations at 64, 128, 256 and 512. Each test world has a new reflective coating shared by the organisms. The eye also sees other bodies. The policy never receives positions, identities or the hidden effects of surfaces.

1. **Home.** Use the original four spectra and the original assignment of two safe and two harmful materials.
2. **Reversed.** Keep the spectra and reverse all four effects. Before the first contact the local readings and commands must match home. Later differences can change the geometry, the materials consumed and the number of bodies.
3. **Unfamiliar.** Draw four new spectra independent of the previous ones. Apply the original assignment in the new order.

In all three conditions, a given material has a stable effect during the contest. A source population from random evolution had no stable effects. Its stored assignment was arbitrary and unused. We can test those descendants by the same procedure. Use donor seed 80,500 and contest seed 90,500 above the policy seed. Use the same assignment of draws across all tests of a policy and blocks of 32 steps.

## What would constitute a local advantage?

For each contest count decisions made alive by each side, including a terminal decision and the contributions of all descendants. Compute the share made by the original side. Average that share across the two starting arrangements. A value of 50% means even participation. Also check differences in births, deaths, meals, injuries, remaining numbers and total decisions. Time share is relative. A family can dominate in a world that later goes extinct.

The **primary measure** is the original side's share at 512 steps on home minus reversed ground for stable ancestors competing against zeros. Compute this difference within each source world. A world without donors contributes zero to the difference and has no defined share. Show the number of occupied sources and the conditional shares separately. A positive difference would indicate that the original relationship changes competition in favor of the expressed weights. It need not imply an absolute advantage at home. Compare each share with 50% to distinguish those claims.

Use the same analysis for the silent comparison, unfamiliar ground, and random ancestors as secondary tests. Consider how much of a pattern survives when home materials are unavailable. Keep the first policy for development and report all others even if no donor survives. Average across worlds and then give each of the seven follow-up policies equal weight. Use 32,768 paired resamples of whole policies, seed 258201, for descriptive pointwise 95% limits. The contest measures a consequence of inheritance. It does not establish that any particular contact decision caused the trait to spread during evolution.

## Development with policy 197011

The [paired contests](../results/home-ground/) passed their accounting, command, inheritance and label checks. Of 96 sources with stable effects, 76 supplied donors. With the original connections against zero, the originals accounted for 45.89% of decisions among occupied sources on home ground, 45.53% on reversed ground and 43.78% on unfamiliar ground. The primary contrast including empty worlds was **+0.28 percentage points**. The original connections lost overall to zero on both familiar grounds in this fit. Against their silent copies they obtained 52.78% at home and 49.92% after reversal.

The random-effect sources supplied 88 sets of donors and gave a home minus reversed contrast of +0.54 points against zero. Both sides were exactly balanced after reciprocal placement of identical pairs in all six tests. Report the seven other fits without changing the procedure and exclude this one from estimates.

[Reproduce the contests](../alife/experiments/home_ground.py) · [Recover the groups and scores](../alife/analysis/home_ground.py)

## Repeat with fresh donor histories

After the first seven follow-ups the primary contrast was +3.16 points [0.21, 6.36]. The expressed side's mean share at home conditional on donors was 51.61% [49.20, 53.88], and the home advantage relative to a silent copy was less clear. The [replication of the newborn test](disposition-check.md) already had fresh population histories, in which the newborn effect was smaller.

Use these additional [populations](../results/disposition-check/populations/) to repeat the **full** reciprocal contest. Add the same 300,000 offset to the donor and contest seeds as in the population repeat. Change no other settings. Keep the original primary measure and estimates, report all seven follow-up fits and show both sets of results side by side. These are independent samples of worlds for the same fitted policies. A second observation with these weights is not an additional training fit.
