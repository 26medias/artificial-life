# Will regulation learned in a current help a moving body?

[Artificial Life](../README.md) · [Plan 80 in the research log](README.md#80--can-a-stationary-feeders-brain-guide-a-moving-body) · [Glossary of worlds and bodies](../GLOSSARY.md#worlds-and-bodies) · [Read the results](roaming.md)

> Food used to pass a stationary animal in a current. Now food lies under four feeding tips, and a choice of where to eat can move the animal there. We keep the same trained brain and change what an action does.

A [stationary body](hunger-design.md) learns to stay alive as meals pass its inlets. Some meals wound it as they restore energy. In the first set of four controllers, the network without passive signal retention lived longest. Its [responses to a familiar risk](need-design.md) depended on previous internal measurements. Does its use of reserves still help when each meal moves the organism into a new scene and leaves less for the next visit?

We chose the leading treatment using seed 187101. A second set of weights had finished training when we specified this transfer. No fitted controller from that study had acted in the spatial world. Show the first set separately and use the seven other training seeds for estimates. Make no changes to trained weights.

## Exchange the world and the motor

Reuse the [spatial materials](mosaic.md) and their local array of texture receptors. In a periodic square eight units across, each of 64 unit cells begins with five food units. Independently fill each cell with one of six equally likely materials. Each has a six-band signature drawn uniformly on [−1, 1] within a world. Three materials injure on contact, selected at random independently of the signatures. The field persists. Each reading has independent normal noise of standard deviation .025 per band.

Start each body at a uniform continuous position, with a uniform orientation in the plane. Give it four equally spaced tips, each 1.2 units from its center. At every decision it measures the local spectrum at every tip. Neither remaining stock nor the effect of a material is visible. The body also senses both internal reserves and the sign of its previous contact. A waiting body stays in place. An opening draws up to five food units at that tip. In the mobile body, opening also moves the center to that point. Its orientation stays fixed. An anchored body stays centered and samples at the very same reach. The controller's score at an inlet can only use the local embedding, recalled effects and the two concentrations, as in training.

Resolve all requests from a cell together and divide the available stock in proportion to demand. Each unit received restores one energy and, on a harmful material, costs one integrity. Positive intake produces the corresponding binary feedback at the next decision regardless of amount. Zero intake produces no feedback. Energy and integrity begin independently on the integers 1 to 12. The [original metabolic rules](hunger-design.md) still apply, including death at either zero. No additional movement cost, reproduction or age limit applies. After intake, replenish a fixed fraction of the missing stock. The body cannot consume the replenishment until the next decision.

## Five matched settings

| Setting | Bodies per world | Motor | Replenishment |
|---|---:|---|---:|
| Anchor | 1 | Reach | 100% |
| Stride | 1 | Move | 100% |
| Limited anchor | 1 | Reach | 25% |
| Limited stride | 1 | Move | 25% |
| Shared | 8 | Move | 25% |

In the shared setting bodies compete only by changing stock. Their tips cannot detect one another. This setting asks about the effect of resource competition. It cannot test cooperation or signaling. The anchored and mobile bodies in isolated trials have the same initial views and action draws. The shared setting has the same map but the joint initial sample and action streams can differ with population size.

Test all four trained treatments. In the three trained with internal measurements, repeat with both fractions replaced by .5 throughout life. In the controller without passive retention also block associative recall alone or together with those constant readings. Block the recall vector both for scoring an inlet and for reporting familiarity to the regulator. Keep the store writable. As a separate control, use that same intact controller with a new random spectral field every step but leave the underlying mapping, physical outcomes and stock unchanged. In this condition all tips in a cell still share its current appearance.

## Comparisons

Use 48 decisions, four batches of 256 worlds for each training seed and condition, seeds 189101 through 189104. Start each life with the trained base weights, an empty store and zero regulator activity. Use matching world seeds for every treatment. Keep seed 189001 separate for execution tests. Check surface access, movement, resource conservation, dose, deaths and agreement through the first decision where the protocols coincide.

**Primary test.** Under limited stride compare time alive for the immediate controller against the same controller with reserve readings fixed. Time alive counts survival after an action, including zero for a death on the first step. Include all starting bodies. Compute the contrast within each training seed and average across the seven follow-up fits. Use 32,768 paired resamples of whole fits and seed 189201 for pointwise descriptive 95% intervals.

Compare the size of this change between anchored and mobile bodies with and without depletion, and between isolated and competing bodies. Report independent training without the internal sense, loss of recall and the effect of an unstable appearance. Also report the survivor fraction after 48 decisions, attempts, food, damage and deaths by cause. A body can sample less often because it is dead. Present cumulative totals per starting individual separately from rates per opportunity alive. Store enough information to audit the balances and reproduce individual choices.

A positive result would support transfer of the use of internal readings across this change of body and world. The action vocabulary, receptor channels, damage law and metabolism remain closely related to training. A controller can also exploit the deliberate link between a receptor and its corresponding action. We do not infer a general drive to explore, nor that a body represents a map.
