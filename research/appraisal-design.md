# Can an internal signal predict injury before contact?

A body faces a fresh, unfamiliar material. Its last few experiences have been painful. It can sample this one or keep its intake closed. In the [movement experiments](priors.md), injury could make an unfamiliar surface more or less attractive depending on how the world was generated. In the [regulation tests](regulation.md), some networks used internal concentrations a great deal and others ignored them.

Here we want to know whether **two bounded internal signals can acquire a specific, testable interpretation**. Can one anticipate a beneficial contact and the other injury? Do signals with that interpretation change behavior? Is there a cost relative to leaving the interpretation entirely open?

## Opportunity and uncertainty

Build a separate local surface assay with a variable number of intake sites. Each receptor measures the surface at its own site whether or not the body opens. Each surface has a novel continuous six-channel signature and a fixed physical effect during its residence. The organism receives evidence about that effect only after sampling it. It can also decline all available contacts. There is no sensor reporting safety, freshness, the current environmental regime or the consequence of a prevented contact.

An unobserved two-state process varies the fraction of new harmful materials. A material already present keeps its effect even if the environment changes. Surface persistence and random permutations of position permit the body to re-encounter the same material. One bad experience with a familiar surface can stay relevant even after the broader environment improves. This is deliberately a minimal assay for inference under selective feedback. It makes no claim about long-distance sensing or locomotion.

## What to change

Give all bodies the same pointwise encoder and decoder, private associative records of contacts, and learned intake scores at every site. Use recent sensory embeddings and observed feedback to drive secretion into a pair of pools with fixed decay, saturation and inhibition. Use the concentrations for decisions and for regulation on later ticks. There is no direct global history input to the action readout.

- In the latent condition, optimize behavior and sensory reconstruction. Neither concentration is assigned a meaning.
- In the grounded condition, also penalize the difference between the two concentrations before acting and the subsequent two contact readings, benefit and injury. Calculate this loss only when a real sample was taken. This is a training pressure, never an observation.
- Compare against the same forecast objective after a learned transformation of the concentrations. This allows prediction to help training without prescribing which pool means what.
- Train a policy with the global signals held constant. It retains individual associations. Also test direct secretion with no passive retention.

Avoid claiming that the signals are calibrated risk estimates merely because the loss encourages them. Selective exposure, the ability to seek known beneficial surfaces and the dynamics of decay can all change the interpretation. The assay concerns functional analogues of anticipation. It cannot demonstrate a subjective feeling.

## Tests before interpreting an internal state

Use ordinary behavior, including refusals, with fixed policies. Test surfaces that linger, a stream of entirely fresh surfaces, independent conditions over time, longer predictable stretches and changes in the number of local intake sites. On fresh single-site streams an observer who knows the transition rates and sees the same history of outcomes can calculate the posterior probability of injury. Compare both voluntary performance and forced histories against that reference. Keep those calculations outside the brain.

Branch the same individual at contact. Let the same surface help one twin and harm the other. After matched periods without sampling, present either the original surface or a novel surface to both. Exchange concentrations while preserving all records of the particular material. Score both intake probability and each signal, including the decay of the difference. Test removal of recall and replacement of the two concentrations separately. An effective response to a novel surface after repeated injuries is distinct from remembering the harmful surface itself.

We expect individual memory to help with persistent surfaces and a global state to help with fresh surfaces in correlated environments. We expect the forecasting objective to improve direct prediction from the named channels. Whether it enhances or impairs return, whether the sign of each drive remains interpretable and whether the trained policy explores after an injury are open questions. We will set budgets, seeds and principal comparisons after engineering pilots and before the comparison runs.
