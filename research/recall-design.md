# Which private memory carries a learned escape?

[Artificial Life](../README.md) · [Plan 77 in the research log](README.md#77--which-memory-tells-a-creature-to-dodge) · [Glossary of brains and memory](../GLOSSARY.md#brains-and-memory) · [Read the results](recall.md)

> An animal gets hurt. Its next dodge could come from the memory of that object, a change in its body or a general tendency to move after injury. In a simulation we can give a healthy copy just one piece of the injured animal’s past.

One injury can change how a body reacts when the same material returns. [Removing both kinds of association](escape.md) abolished the response. [Changing the regulatory signals](aftereffect.md) had a small average effect on a later decision about a new material. What happens if the organism remembers a gain in one part of its brain and an injury in another?

We previously [exchanged four kinds of private state](priors.md#swap-parts-of-two-memories) in a body that could sense motion and proximity directly. Its contact records usually carried the effect of a familiar encounter. Here the body must derive motion from a sequence of spectral images. The motor, body and training experience also differ. We can test for a similar division of labor across these controllers. We cannot attribute a difference solely to the sensors.

## Give one individual two pasts

Reuse the eight pairs of [fitted optical controllers](escape-design.md). Neither the eye nor the policy undergoes additional training. For each, simulate 512 new pairs in two batches of 256 from seeds 186101 and 186102, shared across all fits. Use 186001 for execution checks. The first training pair contributed to the original protocol development. Report it separately.

As before, give a resting body a single contact on the sixth tick. One copy receives a gain, its twin an injury. Hold still for eight blank ticks. At that point body measurements, posture, empty images and the most recent optical frames must match exactly. The simulator keeps a different running balance of outcomes, which neither enters the sensors nor affects the mechanics. The body's learned state can differ.

Independently choose one of the two copies as the source of each of these four parts.

| Part | Private state that moves together |
|---|---|
| Record | Stored contact keys, effects and occupancy |
| Synapses | The matrix of individual weights updated from contact |
| Working memory | Recurrent hidden activity |
| Regulation | Recent frames for the regulator, clock, secretory drives and concentrations |

The entire record associated with the same material moves as one unit. The sensory buffer stays in place. No information about the exchange goes to the body. Once the parts are assembled they interact normally. Even when the initial concentrations come from the gain copy, the controller can still produce a new response from the transferred injury memory.

## Test the effect in actual motion

Use every one of the 16 possible combinations. Present three images of an approaching surface before letting the organism move. At its first free decision the surface is .68 units away and moving at .12 units per tick. Start it from a new direction relative to the conditioning contact. Follow 14 decisions, including rest, with identical action draws across copies. Measure escape as no contact during those decisions. Also measure first movement probability, signed expected movement toward the surface and effort over the first four steps. Count movement through the contact step only. In this geometry contact is possible on step three, so the fourth step could otherwise respond to a new outcome.

Run the same experiment with a novel material. Also repeat both tests after 96 blank ticks. Include both temporal and snapshot eyes. Exchanging all four parts must reverse the two complete histories for these outcomes. Check the original and swapped copies explicitly. Validate that the position, spectrum and receptors match through the first free decision and that the only remaining difference in the physical encounter is an effect applied at contact.

The execution check with seed 186001 found a maximum absolute difference of 1.79 × 10⁻⁷ in the two continuous motor statistics when the same neural state changed batch position. Contact times and effort counts matched exactly. Require exact agreement on the discrete events and an absolute tolerance of 2 × 10⁻⁶ on the continuous values.

## Separate storage from a later response

The **primary comparison** uses the four-image eye, eight blank ticks and the familiar return. Start with every part from the gain copy. Switch the four parts to injury one at a time. Compute how much the probability of escape changes at each switch. Repeat this for all 24 possible orders of the four switches and average the assigned change for each part. Compare the average change assigned to the contact record with that assigned to the private synapses. The four signed changes sum to the difference between fully injured and fully rewarded histories.

Report the full effect, each single switch from a gain history, and each single replacement in the injury history. With working memory and regulation fixed, compare the effect of changing the record when synapses indicate injury with the effect when synapses indicate gain. Average that difference across both choices of the two remaining sources. A large interaction can make the response depend on which memory we change first.

Include all paired trials. Calculate differences within each fit. Report descriptive 95% pointwise intervals from 32,768 paired resamples of the seven follow-up fits, seed 186201. The 24 orders are arithmetic decompositions of the same 16 measurements. They do not add independent evidence.

Artificial combinations can be unfamiliar to the controller. A large change on transferring a record tells us about information stored at the exchange time. The regulator or recurrent network could still be important when encoding that record or acting on it. Learned avoidance, physiological regulation and subjective fear are distinct claims.
