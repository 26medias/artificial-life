# Can a body learn to escape an approach using images and a single past injury?

[Artificial Life](../README.md) · [Plan 53 in the research log](README.md#53--is-one-injury-enough-to-learn-to-dodge) · [Glossary of senses](../GLOSSARY.md#senses) · [Read the results](escape.md)

> An animal sees an object coming back after a painful touch. Its eyes measure light. It has to work out motion from the changing picture and use personal experience to tell whether getting hit would be bad.

The [stationary eye](looming.md) learned to forecast skin contact. The [earlier moving controller](approach.md) had direct access to relative velocity and distance. What happens when the moving controller can see only unsegmented optical bands? Can one collision change how it reacts to the next encounter with a material? Does a temporal eye help compared with a snapshot eye feeding the same recurrent brain?

## Identical bodies and different eyes

Load the eight pairs of encoders and contact heads from study 51. Keep those parameters fixed. Both bodies receive 64 rays covering the full circle with range 2.2. The six-band readings are zero where nothing is visible. One eye processes four consecutive images with an empty history at birth. The other always processes four copies of the present image with the fitted snapshot network. Each controller can still use its recurrent state over time. No direct surface speed, range, index or simulator occupancy flag crosses the sensory boundary. The controller determines whether a ray has a nonzero reading itself.

At each ray concatenate 16 encoded features and five local contact logits, passing them through tanh after dividing by two and six respectively. These logits were trained on a stationary body. When the body moves, its own motion also changes the image. A separate learned key for the present color can address personal associations formed through touch. Both actors have 13,916 trainable parameters, 18,915 frozen eye parameters and 5,776 bytes of private state in the reference format.

Use the [hybrid navigator](../alife/neural/navigation.py) with attention, eight associations, a private plastic map, working memory and four internal concentrations. A neural regulator takes the last three internal frames and the current concentrations every other tick. Accumulation, mutual inhibition and decay are separate. As before, the first two drive outputs receive an auxiliary loss for reporting recent gain and injury. The remaining two have no such targets. No signal is trained to mean fear, approach, escape or a desired direction.

## Reinforcement learning and pilot

Use the [encounter habitat](../alife/habitats/encounters.py) with a periodic square of side eight. A body of radius .085 can rest or propel itself .065 per tick along one of eight bearings. Each life has four independent random unit tactile signatures. Each independently gives either +1 or −1 with equal probability, fixed within a life. Appearance is a noisy version of tactile identity with .035 standard deviation per band. Surfaces have radius .115. Five are in the scene initially. Four drift independently. One is launched towards the body, with a lateral offset uniform from −.26 to .26 and forward distance .90. Every 12 ticks a new release replaces the oldest surface. Speeds range from .075 to .15. A surface disappears after contact. The outcome of a contact can reach the brain only after the movement that produced it.

Optimize net gain minus injuries and .016 per active step. Train 1,000 updates of 192 new 96-tick lives with [the actor-critic objective](../alife/learning/encounters.py) and Adam at .002, gradient limit one, entropy weight .002 and a .2 coefficient for reporting recent outcomes. The eye reconstruction term has no trainable parameters. Within each pair, match trainable initial weights, surfaces and action draws. Actor seeds are 161011 through 161079, adding 2,000 to the corresponding eye seeds. Use the last update.

We ran a preliminary 350 updates with actor seed 161001 and the first existing temporal eye. In 256 paired trials with seed 161003, a surface appeared at .75 with no advance warning. At speed .12 contact occurred on all returns after gain and 52.7% after harm. At .18 every trial made contact. Net reward in 512 free lives with seed 161005 was 1.33. Without associative recall and plastic responses it was −.07. These diagnostics motivated the tests of reaction time and motion history. The small CPU execution check used three updates with eight six-tick lives. Neither pilot actor enters the main comparisons. The first trained eye was among those used for protocol development, so also show the estimate omitting that pair.

## Matched returns

Use 1,024 pairs per fit from seed 161101. Force rest until initial contact on tick six. Give the same surface opposite signs in the two branches. After eight more empty ticks, present a single surface in a new direction. Free movement lasts 14 ticks. Contact is counted at most once. Use the same action draws in each branch.

In the main test the body sees three preceding frames at forced rest. At the first free decision the surface is at .68. It has speed .12 and would make contact after four ticks of a direct approach. Compare reversal of its velocity and a path that clears the body by .045. All three paths share exactly the same current image. Confirm that no contact was possible in the three previous ticks and check every trajectory against the resting counterfactual. Test the response to a novel material with independent effect as a control. For sudden appearances keep those three preceding frames blank to match age and the phase of hormone release.

- **Primary conditioning contrast.** Probability of contacting the returning surface after gain minus the probability after injury on direct approaches. Compare this with the gap for a novel surface. Report the two probabilities separately. Approaching a helpful surface and avoiding a harmful one can both increase the difference.
- **Primary motion contrast.** On the injury branch compare the initial probability of active movement on approach minus retreat between the history and snapshot bodies. Also report signed radial movement, transverse movement, the initial drive and pool readings, and effort over the first four decisions. A motor response need not be straight withdrawal. Lateral motion can prevent contact.
- **Reaction time and interventions.** Repeat with no advance frames at the same present distance, with direct speed .18 and distance .75 at sudden appearance, and with a four-tick warning at .075 and .18. After conditioning, repeat the ordinary return with copies of the last image, the five forecast inputs zeroed, the two association pathways muted, or regulation suppressed. Suppress each from the beginning of the return, including its three forced observations. Compare with bodies that had no earlier contact. Silent recall retains a recurrent history. Suppressing the logits leaves the embedding intact. Muting regulation after conditioning leaves any earlier consequences of the pools in memory.

## Free lifetimes

Draw 2,048 new lives per fit with seed 161137. No imposed initial contact, pause or paired sign assignment. **The primary performance comparison is net reward with a history eye minus net with a snapshot eye.** Include worlds with no contacts and worlds with entirely helpful or harmful surfaces. Report total gains, injuries, movement frequency and the fraction avoiding all injury. Repeat on drifting releases, with twice as many surfaces and with motor inertia .65. In ordinary worlds test bodies that stay still, move at random, receive no history in the visual encoder, lose both private association pathways, have their regulation suppressed, or have their five direct forecast inputs muted. These changes can affect which experiences are available.

Average trials within each training pair first. Use 32,768 paired bootstrap draws over the eight fits with seed 161151 for descriptive 95% intervals. Report all fits. The experiment can support a claim of conditioned avoidance with an acquired sensory association. It cannot establish subjective fear, a necessary endocrine mechanism, long-term survival or a response to strategically pursuing attackers.

## Inspect one pair

[Compare gain and injury](https://26medias.github.io/artificial-life/inspect.html?record=escape-conditioning.json) or [hide the first three images](https://26medias.github.io/artificial-life/inspect.html?record=escape-preview.json) for the same individual. At tick 17 the actor has its first free choice. The six bands are its actual image. The two observer overlays are computed after the decision and are used to draw the rays.

Both recordings use the first history fit and a separate seed, 161173. The [recording script](../examples/record_escape.py) selects the first of 32 trials with contact after gain, an escape after harm and a second injury when the early view is missing. It finds the third pair. The [complete observations for this fit](../results/escape/evaluation/history-161011.json.gz) use a different seed and include every trial.

```bash
python -m examples.record_escape --out runs/escape-view
python -m alife.experiments.evaluate_escape --root results/escape/policies --out runs/escape-check --seeds 161011 --modes history
```
