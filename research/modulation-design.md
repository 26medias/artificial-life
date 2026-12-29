# Can private physiology regulate the persistence of an association?

[Artificial Life](../README.md) · [Plan 08 in the research log](README.md#08--when-should-a-creature-stop-trusting-old-memories) · [Glossary of brains and memory](../GLOSSARY.md#brains-and-memory) · [Read the results](modulation.md)

> One bad meal might be an exception. It might also mean that the whole food supply has changed. Here a small network inside the animal can turn down the influence of older encounters after a surprise.

[Retention experiments](retention.md) found that durable memory can improve benefit while prolonging mistakes in a changing world. In the original [learning study](adaptation.md) suppressing the endogenous regulation pathway barely changed the score. We now give a small, separately trained network a specific opportunity to affect behavior through a private store. We ask whether temporal accumulation adds anything over direct neural signaling.

## Design before training

Freeze the five original hybrid policies and replace the short queue by the 80-entry association store under the previous conditions. Each entry has an additional private strength. At each tick all older strengths are multiplied by one scalar in [0,1] before incorporating the latest contact with strength one. Matching for writes and the order of eviction are unchanged. Retrieval weights multiply by strength. The other memory systems remain intact.

The added controller sees three frames comprising the previous sensory embedding, predicted outcome, actual sensed outcome and their difference. Two neural outputs control two concentrations. One network uses leaky saturating reservoirs with the same two-channel kinetics used in the framework. The other sets concentrations directly to the current neural outputs. Both see previous concentrations and use the same number of parameters. A learned affine projection and sigmoid produce the multiplier. This is a new path deliberately connected to memory. It is distinct from the pre-existing four-channel regulator in the frozen brain. Performance cannot demonstrate the spontaneous emergence of a hormone or an emotion.

Use five paired training seeds with 500 updates of 384 lives of 48 decisions. Each world has 16 materials and three sites. Effects reverse together at an unannounced random time from decision index 9 through 39 with probability 0.75. Otherwise they remain fixed. The only optimized parameters belong to the new network and its readout. Use the prior actor-critic and sampled forecast losses. There is no supervision of the multiplier, change time, unchosen outcomes or correct actions. Keep all final fits.

## Predefined checks

- On an independent calibration batch select the best **constant** retention per base policy from 0.50, 0.80, 0.90, 0.94, 0.97, 0.98, 0.99, 0.995 and 1. Measure this baseline and the fixed 1 baseline against each learned regulator on unseen worlds. Also compare a controller with fewer stored entries.
- First test fresh lives from the fitting distribution. Include longer stable conditions, simultaneous reversals, independent reassignment, high observation noise, scrambled cues and changes in the number of available materials. Measure whole-life scores, loss just after a change and recovery.
- Record the private multipliers and replay them through a fresh copy of each life. A self replay should reproduce the behavior. Replay another world's contemporaneous sequence in the recipient to preserve the distribution and timing of the multipliers but break their link to personal experience. Keep the learner outside the intervention.
- Measure what happens to the multiplier before and after unsignaled changes. In a paired intervention, hold history and the scene fixed and vary only the last received outcome. Compare surprising benefit to surprising harm. Time this change to the receipt of feedback, one decision after the action.
- Distinguish better performance than fixed decay, an effect of individual feedback and a specific benefit of reservoir kinetics. None implies the others. A specialized global reset can be counterproductive after a change that affects only a few materials.

## Follow-up after the 500-update results

Across five fits the instantaneous output outperformed the specified leaky kinetics on the training distribution. One hypothesis is that fixed coefficients require more optimization to deliver sharp responses. Another is that the timing of rapid change makes a slow signal genuinely less effective.

1. Repeat both designs from their original initializations for 2,000 updates. Retain the first 500 updates for comparison. Add a third condition with four trainable outer parameters, the two uptake rates and two retention factors. Bound each by a sigmoid and initialize at the original values. Keep cross-inhibition fixed. Evaluate every final network using the same cases and fresh test and calibration seeds.
2. For each fitted network repeat the probe of forced feedback after eight contacts. Separately intervene on the controller's internal forecast channel to test whether harm alone is sufficient to lower retention, or whether its expected probability matters.
3. Measure whether replaying another individual's modulation timing changes the score more when changes are asynchronous than when every life reverses at exactly the same tick. Use the same life lengths, probability of a reversal and number of materials for both tests. A shared switch could make another world's timing informative.

These exploratory tests follow the first measurements. They cannot establish a universally optimal timescale or interpret the learned concentrations as subjective experience.

## Channel intervention

The extended training runs settled on strongly different retention factors in the two pools. A trained time constant alone says little about how much a signal matters. On a new set of 2,048 worlds at seed 450743, record both levels of every individual. Substitute the corresponding trajectory from a different world for either pool separately, or both, **after** each kinetic update and **before** the multiplier is computed. Feed the imposed levels into the next step. Replacing both should give the same actions as receiving the donor's recorded multiplier. A replay of both of the subject's own levels should preserve all actions. Include transfer to stable lives, asynchronous reversals and changes of one pair of materials. This is a closed-loop intervention for the recipient. The donor remains a fixed recording. Neither single-channel intervention isolates a unique additive contribution because the two levels interact.
