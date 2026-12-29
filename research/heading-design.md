# Can incoming motion hide a learned ability to respond to need?

[Artificial Life](../README.md) · [Plan 110 in the research log](README.md#110--can-incoming-motion-hide-a-learned-ability-to-respond-to-need) · [Glossary of experiments](../GLOSSARY.md#experiments)

> A creature travels between two former meal sites. Continuing straight can agree with hunger or lead it the wrong way. Approaching from the side gives either site a chance to draw the animal off its current course.

A [change to the end of a guided path](sites-design.md#follow-up-after-seeing-the-results) produced a surprise. Five fixed-trained policies always reached the site straight ahead on the two aligned approaches. On a sideways approach, those same policies went to the site associated with the lower reserve more often than to the other one. This was discovered after looking at the first set of fits. We use them only for design, implementation and debugging here.

We will test whether this dependence on the last approach repeats in a **new set of 24 trained controllers**, and which inputs to the action network can cause it.

## Replication

Train a separate frozen [local encoder](../alife/learning/routes.py) with each seed 297101–297124. Use the identical [single-source preparation](homing-design.md) to fit a new structured policy from each corresponding seed 317101–317124. Keep the training law, optimizer, initialization procedure, 600 batches of 192 lives and 192 decisions per life. Include every start. The trainer has no access to the guided tests.

For each policy draw 512 situations with seed 750,000 above the policy seed. Test the plane using the [two-site approach comparison](sites-design.md#follow-up-after-seeing-the-results). Include both nutrient assignments and both needs, with six decisions after release. Supply no meal or spatial cue at release or afterwards. The host records paths through the two former sites. The immediate goal of the test is measurable only to the observer.

The last guided step can point directly toward the older site, directly toward the newer one or at right angles to both. Call these conditions **forward**, **reverse** and **side**. Their endpoints, durations, intake times, reserves and random draws match. Their intervening routes differ. The forward and reverse paths have the same multiset of executed commands.

Score each test as +1 for reaching the site of the depleted nutrient first, −1 for the alternative and zero for a tie or miss. Average over both needs, assignments and worlds before making any cross-fit comparison. For clarity report this score in percentage points. **The primary contrast is side minus the mean of forward and reverse**, for the intact policies. We predict a positive difference. Use the mean of the 24 independently trained policies and pointwise descriptive 95% intervals from 32,768 resamples of whole policies with seed 887201. All other tests are secondary.

## Change only what the motor scorer sees

The actor receives features for each command, including these two.

- A flag marking the last executed command.
- The dot product of that option's calibrated effect with the last measured movement divided by the square root of one plus its squared norm.

It also receives directions relative to stored intake locations, the latest chemical reading, current needs, intake flags, distances and regulatory state. We can change the two named inputs **at the first free choice only**, after all movement records, calibration and concentrations have incorporated the actual trip. Let later decisions use ordinary sensory feedback about the actions actually taken.

On each aligned arrival, substitute the last-command flag from the paired side arrival. Separately substitute the measured movement from that arrival only when computing the dot product with the recipient's own calibrated command estimates. Also replace both together. Leave every other action feature in the recipient unchanged. Test the reciprocal change on the side arrival using each of the two aligned arrivals as a donor. Repeat with the recipient as its own donor and require exactly the same decisions.

The planned comparisons are the mean change in the score on the two aligned routes and the change when transferring their readings into the side route. Report each feature separately as well as both together. Also measure which command was chosen first, the probability of reaching each physical site first, and the fraction of pairs in which both copies reach their respective needed site. Require zero score and identical choices with current reserves hidden after release. As a second negative control, erase the directional projections onto both displacement records during free movement.

An ability to redirect a return with these substitutions would locate a causal influence at the interface to the motor system. Substituted readings can be internally inconsistent. A side arrival can also change regulatory history or calibration. No result would establish which internal signals dominate a spontaneous foraging trip. An analysis of such trips would require separate evidence.

## Reporting

This is a replication by the same investigators in the same codebase. It uses new sensory fits, policy fits and evaluation worlds. It is not independent external verification. We will report all fit-level outcomes. No subset of policies selected on the basis of the current score will define a confirmatory result. We will retain zero effects, reversals and failures. A departure from this design will be documented.
