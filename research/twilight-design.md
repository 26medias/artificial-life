# Can a moving body learn the link between its own senses?

[Artificial Life](../README.md) · [Plan 61 in the research log](README.md#61--can-a-moving-animal-teach-itself-to-recognize-smells) · [Glossary of learning](../GLOSSARY.md#learning) · [Read the results](twilight.md)

> The animal has one short day to learn which sights go with which smells. It can move, so it chooses some of the examples it learns from. We can copy it at dusk and switch off just the connections it formed that day.

[Motor transfer](nocturnal.md) · [Private sensory learning](rewiring.md) · [Controller](../alife/neural/twilight.py) · [Habitat](../alife/habitats/vapor.py)

A stationary body could learn a useful association between sight and smell from independent scenes. The world of a moving body is more complicated. It may encounter the same four materials repeatedly. Its current surroundings depend on where it chose to go. Odor can persist after its source has gone. Does the body's own experience provide enough information to guide its movements when it loses sight?

## One life

Use the [96-tick schedule](nocturnal-design.md) with the same costs, launches, body and chemistry. Reuse the eight trained motors, including their recurrent cells and regulators. Remove both sensory encoders. Keep all motor parameters frozen. This is a sensor replacement in a trained controller.

Each individual starts with a random order of the nine chemical channels. This order applies at every site for the entire life. The organism receives measurements in that order. No label identifies a channel's physical origin. For 48 ticks the body gets both arrays. Its direction and memory during these ticks use only light. Then the optical array closes for the remaining 48 ticks.

Maintain separate four-frame histories of spatial means over all light and odor receptors. Keep the preceding odor frames at the switch. Use zeros for missing history at birth. Average over the four frames, subtract the mean chemical channel level in the odor vector and normalize each vector as in the stationary test. Each daylight tick, use the private [prediction error rule](../alife/neural/pairing.py) to update 54 zero-initialized weights from simultaneous nonblank vectors at rate .1. Contact feedback never enters this update. The weights freeze when the light is lost.

On contact, write the preceding measured vector and signed effect into an eight-record store. A visual record contains its six readings followed by nine zeros. An odor record contains six zeros followed by its nine readings. In light the query has only a visual component. In darkness it has both the predicted visual vector and the measured odor vector. Each dot product therefore uses the appropriate component for that record. Changing the private map does not change the similarity of two odors. All conditions use the same learned conversion from recalled effect, match strength, intensity, bearing change, bodily state and recent feedback to the next movement.

## Forks at the switch

Start every arm from the same physical and private states after 48 daylight actions. Reuse movement draws and future release schedules. Track gains, injuries, movements and net over each 12-tick block in darkness. Include every life. These are matched comparisons of complete future trajectories.

| Arm | Only change at the switch |
|---|---|
| Paired | Keep the map acquired during movement |
| Zero | Set the map to zero. Visual records contribute a constant small similarity weight of exp(−8) |
| Shifted | Rebuild the weights from zero with the same sequence of visual vectors, pairing each with the odor vector 24 ticks away, wrapping within the preceding 48 |
| Reconnected | Randomly permute the rows of the acquired map. Preserve the magnitude of the matrix |
| Donor | Substitute the preceding individual's map after the observer matches the donor's wiring to the recipient. Wrap within each fit |
| Clear | Discard the episodic records and pending contact once. Retain the map |

The shifted control preserves all measurements in each array. The numbers of overlapping nonblank measurements can differ. Report the number of usable paired and shifted updates. The donor control supplies privileged information to the experimenter at the intervention.

**Primary comparison.** Mean net over ticks 48–95 for paired minus zero. Shifted and reconnected comparisons ask how much correctly timed and correctly connected associations matter. Repeat the paired, zero and shifted arms with a faster .5 update, one frame of history, only the latest release retained, all surfaces drifting, effects reversed at the switch, and a smaller body with 32 rays and three chemical sites.

**Transfer of the acquired map.** Copy only the weights after 48 ticks under the standard condition. Run the stationary [two-contact probes](calibration-design.md#a-test-that-cannot-teach-the-association) on entirely new materials, preserving the body's wiring. Compare all maps before any dark action. These independent probes have no effect on movement.

Use 2,048 new lives per motor, with seeds 169031–169038 in actor order. Draw separate stationary tests with seeds 169051–169058. Average lives within each motor. Resample the seven follow-up motors jointly across conditions 32,768 times with seed 169151 for descriptive pointwise 95% intervals. Report actor 167011 separately. A result in a trained motor cannot establish that a newborn can learn both movement and sensory coordination unaided.

## Pilot outside the estimates

A CPU pilot with the first motor, 512 lives and seed 169001 tested four frames and one frame. With four, dark net was −.018 with a zero projection, +.028 at rate .1 and −.077 at .5. With one frame the corresponding values were −.024, +.059 and −.057. Under four frames, rate .5 reduced injuries relative to zero but also reduced gains and increased active movement. The main four-frame window and .1 rate carry over from the stationary study.
