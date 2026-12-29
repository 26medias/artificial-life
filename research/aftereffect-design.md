# Can a familiar danger change a later decision without touching the body?

[Artificial Life](../README.md) · [Plan 55 in the research log](README.md#55--can-a-close-call-affect-what-an-animal-does-next) · [Glossary of brains and memory](../GLOSSARY.md#brains-and-memory) · [Read the results](aftereffect.md)

> A close call can be over by the time an animal has to decide whether to approach something else. Here we can wait until the first object has left the eye’s recent pictures, then exchange just the lingering internal signals.

A moving organism can dodge a material after one injury. That leaves open a question about how it works. Does an approaching surface leave a state that affects an unrelated choice after the surface is gone? If it does, how much of that change travels through the four internal concentrations?

Use both [optical controllers](escape-design.md) without updating the networks. Their regulators read three recent sensory summaries and previous concentrations every other tick. One output was trained to report recent injury, another recent gain. The remaining two received gradients from the actor and critic. No output is defined to represent fear.

## One outcome, then two encounters with no further contact

Force the body to rest while a surface touches it on tick six. One copy experiences gain and the other injury. Wait eight empty ticks. Keep rest forced. Branch each copy again.

1. Show the old material for four frames. In one branch it is approaching and in the other it is moving away. Use the [matched paths](escape-design.md#matched-returns) ending at distance .68 with speed .12. The last images match exactly. The surface disappears immediately after that image without touching the body.
2. Insert 0, 1, 3, 7, 15 or 31 empty frames. Three blank frames flush the optical buffer. The regulator and recurrent state continue to evolve while the body waits.
3. Introduce a surface in an independent direction at distance .68. Its material and optical noise are new. Measure the probabilities of the nine motor commands on this first image. Test the old material at this new direction separately with the same new optical noise. Neither surface has time to deliver feedback. Use separate copies for each test and delay.

The eye sees the full scene and the body receives the same measurements in all four branches of the test. Only the initial contact has an outcome. The body does not move. Its balance records that outcome but does not enter the sensor. Check all measurements for equality, as well as the absence of contact, the fixed position and the empty image history after three blank frames.

## Intervene on the regulator

Within each kind of past outcome, record the private concentrations and secretory drives from the start of each four-frame presentation through each test. Play back either trajectory while the body watches either presentation. Only replace outputs at the corresponding tick. Preserve endogenous attention, the private records, the working state, the regulator input history and the optical buffer. Replay of the body's own outputs must reproduce its original motor probabilities.

Write `AA` for the motor probability vector given an approaching surface and the regulatory outputs recorded during approach. Use `R` for retreat in either position. Compute three signed vectors per trial.

| Change | Calculation |
|---|---|
| Total | `AA − RR` |
| By changing regulatory outputs | `((AA − AR) + (RA − RR)) / 2` |
| By changing the presentation with outputs held fixed | `((AA − RA) + (AR − RR)) / 2` |

The last two vectors must sum to the first. Working memory formed under different secretions can contribute to the regulatory term. These are interventions on a coupled system. Combining one presentation with outputs from the other may create states the body rarely experiences.

For each vector subtract the gain version from the injury version. This interaction removes an identical response to motion under both histories. Use half the sum of absolute components as its magnitude. For a simple difference of policies this is total variation, the maximum change in probability of any set of actions. The interaction can reach two. Magnitudes do not add, since the pathways can push in opposite directions. Also report the signed change in the chance of movement and in expected motion toward the test surface. Compare both histories individually and the largest absolute concentration difference just before each new surface arrives.

Repeat the natural presentations with associative retrieval and the private plastic map suppressed from presentation onset through the new test. Earlier working memory can still carry a trace of the previous outcome. Keep the original movement interventions separate from this later measurement.

## Comparisons and pilot

An exploratory check used the first trained pair on 128 trials with presentation seed 163001 and a new surface from 163002. With the history eye after injury, the difference between approach and retreat changed the first new motor distribution by .00361 in total variation immediately and .000060 after three blanks. At the latter time its largest concentration difference averaged .00684. The snapshot eye gave .00526 and .000389 in movement and .03310 in concentration. This motivated separating internal changes from motor effects, testing a familiar material too and reporting small effects in probability units. Exclude this trained pair from the main estimates.

Use 1,024 paired trials for each controller. Draw presentations from seed 163031 and test surfaces from 163037, shared across fits. **The two primary measurements are the magnitude of the total interaction and of its regulatory term for the history eye at three blank frames with new material.** Also report the same measurements for the snapshot eye, other delays and the familiar test. Use 32,768 paired resamples of the seven remaining training pairs with seed 163151 for descriptive 95% intervals. Preserve the first pair separately. An interaction can arise from altering a motor preference or from saturation of its output probabilities. None of the measurements alone would establish fear, aversion to novel objects or a survival benefit.
