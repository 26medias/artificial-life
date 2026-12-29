# Will a change of need redirect an unprompted trip?

[Artificial Life](../README.md) · [Plan 111 in the research log](README.md#111--will-a-change-of-need-redirect-an-unprompted-trip) · [Glossary of experiments](../GLOSSARY.md#experiments)

> Guiding an animal through two meals lets us control exactly where it starts. Here we wait until the animal has chosen its own path, copy it in mid-trip and change which nutrient it needs.

On [guided trips](sites.md), changing the last approach can reveal a response to need that is hard to see when one of two remembered sites lies straight ahead. Those histories were imposed by an experimenter. Here the entire history up to a decision, including every encounter and movement, belongs to the agent. We want to know if it will change course when a need changes, and whether that helps.

We have seen the guided outcomes for the original brains and the first five fits of [the replication](heading-design.md). Use the older development controller 227101 for implementation and an excluded pilot. Use **all 24** of the new fit IDs 317101–317124 for this estimate, with no selection by guided score. Do not update any weights.

## A sequence of short experiments in one life

Give each controller 256 new disturbed planes with single sources, as in [the fixed training condition](homing-design.md). Also test the same weights in 256 new three-dimensional volumes with six commands. Set the seeds 760,000 and 770,000 above the policy seed respectively. Each life lasts 384 movements. The creature cannot die here. Low reserves reduce the training objective and the body can recover.

At ticks 0, 8, …, 376 take an exact copy before choosing the next command. Run the next eight movements from each copy. Only the ordinary copy with its real reserves forms the history for the next fork. Give all copies the same random action quantiles, execution disturbances, chemical noise and movement measurement errors by time. Use an eight-movement random draw block. Require a duplicate of the ordinary path to match throughout.

In one copy keep both stores as they are. In the other exchange the two levels once, then let each decay and refill normally. Keep the previous intake pulses, integrated movements, recent frames, calibration, regulatory concentrations and actual sources unchanged. These test bodies have no other way to sense the intervention. In normal play an exchange may be implausible. This is a controlled test of the response to an unexpected need.

## Make the opportunities explicit

A fork is eligible when the creature has already received both nutrients during this life, lies outside both supply radii, did not just receive a meal and has different levels in its two stores. Decide eligibility from the intact history before branching. Include failures to arrive. Never condition on the next choice or what will be found. Use all eligible forks within each fit with equal weight. Show how often these arise out of **all** forks and how many lives contribute. If a fit has no eligible fork, record its conditional measures as missing and omit the corresponding aggregate rather than dropping the fit.

The first movement with any intake in the next eight determines the outcome. Score +1 if the body acquires the nutrient that was lower at the fork, −1 for the other, and zero on a miss or a movement with both. Use the lower level of each copy after the intervention. Thus always reaching the same place in both copies scores zero even if that place normally supplies the lower store. Use a tie for intake of both within one movement, regardless of the precise contact times.

The **primary measure** is the mean score over the two copies of the ordinary controller in the plane, averaged first within each fit. We predict a positive mean. Report percentage points. Show both individual scores, the fraction where each reaches its own lower nutrient first, the fraction where both reach the wrong one and the proportion of first commands that change. Also report the score with zero assigned to ineligible forks, and an alternative that weights each contributing life equally.

## Why might it keep going?

Pair the same exchanges under three diagnostic changes, evaluated from the identical unaltered private history.

- Replace reserve readings with two constants of 0.5 during these eight choices. Require identical commands in both copies throughout, and exactly zero paired preference. Keep the true physical levels in the environment.
- At just the first choice, set the previous-command flag and the directional projection on the previous movement to zero for each candidate motor. Leave the memory update, calibration, displacement projections and all other features untouched. This tests the [incoming movement hypothesis](heading-design.md) with an omission instead of a donor.
- Remove each command's projections onto the two displacement records for all eight choices. Keep both records and their lengths.

Also separate eligible approaches according to the absolute cosine of the angle between the previous physical movement and the axis joining the two fixed supplies. At least 1/√2 counts as aligned. Use the other approaches as a comparison. This split is observational. A training policy determines which approaches it produces.

## Does the response help the body?

For the exchanged body compare the actual mean lower reserve over the eight movements with its value if the body simply executed the eight original commands, keeping the exchanged initial levels. That latter path would have precisely the original contacts because depletion does not change the body mechanics. Integrate its physical stores separately. This is a secondary functional comparison. A contact with the appropriate nutrient could come too late, or exchange a small short-term improvement for a larger loss.

Reconstruct each copy's unwrapped path, first entry movements and resulting stores independently of the engine from recorded commands, initial conditions and disturbances. Verify the effects and positions against simulation digests. Show results on the second body separately. Use 32,768 paired resamples of whole fitted policies with seed 897201 for pointwise descriptive 95% intervals. Only the named unmodified plane comparison is primary. Repeated opportunities and simulations sharing a controller are dependent. No result here establishes that the creature planned its trip in advance.

## Excluded development run

With 227101, 175 of 256 planar lives supplied 4,739 eligible opportunities out of 12,288 scheduled forks. The intact paired score was +53.62 points. Omitting the two recent motor features for one choice raised it to +93.59. Removing both projections onto the displacement records for the full eight choices gave −0.32. Hiding current reserves gave exactly zero.

The exchanged copy averaged 58.32% in its lower store compared with 52.08% under the original movements. On the volume, 110 lives supplied 2,079 opportunities. The intact score was +39.20 points and the lower store advantage was 5.18 points. We reproduced the [pilot record](../results/diversion/227101.json.gz) on CPU and kept the protocol above.

[Branch and reconstruct](../alife/analysis/diversion.py) · [Run the comparison](../alife/experiments/diversion.py) · [Checks](../tests/test_diversion.py)
