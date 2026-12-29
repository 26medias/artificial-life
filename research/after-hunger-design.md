# Does the body keep acting hungry after its reserves recover?

[Artificial Life](../README.md) · [Plan 89 in the research log](README.md#89--how-long-does-a-creature-keep-acting-hungry-after-a-meal) · [Glossary of brains and memory](../GLOSSARY.md#brains-and-memory) · [Read the results](after-hunger.md)

> Two animals can be equally healthy and well fed right now, even if one was recently starving and the other injured. The brain carries slow internal signals. Here we can exchange those signals and watch the next risky choice.

A [visual survival pilot](risk-design.md) showed that current reserve readings can change whether a body accepts a risky contact. That behavior could be entirely driven by what the body senses at the moment of choice. Can a difference in the *past* still influence movement when every current sense and the recent frame buffer agree?

We chose this comparison after seeing the short pilot and part of the training curve for the first extended fit, before evaluating any fitted controller on this task. Use every [extended controller](risk-design.md#follow-up-after-the-pilot) unchanged, keeping the development pair separate. The preparation uses artificial restoration and forced rest so that the past can vary independently of the current body. There is no training in this test.

## Give the same individual two pasts

Use the same forced first contact and the same single returning disc as in the earlier controlled comparison. Allow **16** decisions before the return. At the first step a disc touches a resting body with full reserves. Restore both stores immediately afterward while preserving the contact record. No further surface appears until decision 16. Maintain rest through the first 16 decisions. All movements from the return onward are chosen by the controller.

Change the stores on exactly four consecutive decisions in the waiting period. At the start of the four decisions give one copy 5 energy and 28 integrity, the other 24 energy and 2 integrity. Let normal metabolism run for four steps. Both copies survive. Immediately afterward give both bodies the same reserves. Choose the initial restoration so that after the remaining delay both arrive at the return with **13 energy and 18 integrity**. A delay of d steps calls for 13 + d energy and 18 − d integrity at restoration.

Move this four-step period within the wait to leave 0, 1, 3, 7 or 11 common decision frames before the return. The 0 case restores both stores just before the returning surface appears. The 11 case starts the perturbation immediately after the first contact. Use the same material as before, testing both a harmful and a harmless material. Match the optical sequence, contact history, actual position, motor history and random numbers across each comparison. Do not let age, the release schedule or a record of the experimental intervention enter the controller.

## Locate any remaining difference

After three common frames, compare the **entire private state** of each pair. The short frame buffer, sensory store, image sequence and all body fields must agree. Only the previous neural drive and the accumulated concentrations may differ. The gland computes a new drive every decision before acting. A stale drive should therefore have no effect. Exchange just the concentrations before the three-frame return. Verify that all eight commands, both reserves and the time of contact match the opposite twin's trajectory. A mismatch invalidates that trial. Test equality even when both twins choose the same action.

At delay zero, where earlier readings can still be in the three-frame buffer, exchange only the concentrations, only the frame history, and both. Verify that a joint exchange recovers the other trajectory. Measure the separate effects by averaging the two contrasts for each field while varying the donor of the other. Their sum must recover the full change. Keep the associative record and the current image fixed.

The instantaneous controller still feeds back its previous output to the neural gland. Comparing it with the buffered controller tests the effect of training with different dynamics. It does not isolate passive decay from recurrence in any one trained body. The unfelt controller, which never senses its true reserves, must show no difference between the paired histories.

## Measure behavior and movement probability separately

The **primary comparison** is the probability of contact in the next eight decisions after prior hunger minus the probability after prior low integrity, with three common frames and the familiar harmful material, for the buffered controller. Positive means that recent hunger led to more contact. Each body chooses from the actual action probabilities at every decision. At the opening decision separately report the total variation distance between the two action distributions and the difference in expected thrust toward the approaching surface in units of one full command. Repeat with the harmless material and other delays. A shift in probabilities can be too small to change the sampled commands. A shift in contact probability need not improve survival. Both copies can afford to wait through this window.

Use eight batches of 128 paired approaches on CUDA, with seed equal to the training seed plus 2,000, distinct from the original return test. Average over approaches within each fit, then equally over the seven follow-up fits. Use 32,768 paired resamples of entire fits (seed 199201) for pointwise descriptive 95% intervals and show the individual effects. Report heterogeneity and null results, including an absence of detectable behavior after current readings agree.

### Implementation note on precision

In a two-world CPU test, moving a row within the batch changed a first-choice probability by about 1.49 × 10⁻⁸. Allow an absolute difference of at most twice the float32 machine epsilon (about 2.38 × 10⁻⁷) for exchanged probabilities only. Require exact agreement for the sampled commands, contact times and reserves. The checks on identical histories and the repeated run of the archived trial still require exact equality.
