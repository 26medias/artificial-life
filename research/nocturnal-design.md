# Can a body trained to move by sight use smell in the dark?

[Artificial Life](../README.md) · [Plan 59 in the research log](README.md#59--can-a-daytime-animal-use-its-memories-after-dark) · [Glossary of senses](../GLOSSARY.md#senses) · [Read the results](nocturnal.md)

> A forager learned to move by sight. Halfway through life the light goes out, but odors remain. Every movement costs something, so being able to recognize a smell helps only if the resulting choices are worth that cost.

A [stationary body](coincidence.md) could use chemical measurements to retrieve visual memories. Let a moving body acquire its own experiences. Can it use an old association when the available sense changes halfway through a life? Could this carryover hurt if the world changes at the same time?

[Habitat](../alife/habitats/vapor.py) · [Controller](../alife/neural/recall.py) · [Training](../alife/experiments/nocturnal.py)

## Movement and the passage of time

Use the same [96-tick encounters](escape-design.md#reinforcement-learning-and-pilot) as the earlier moving body. In a periodic square of side eight, five surface slots start with four drifting and one launched toward the body. Replace the oldest slot every 12 ticks. Each surface has a radius of .115, speed from .075 to .15 and one of four signatures drawn for this individual. Each material independently gives a gain or injury with equal probability. The body has radius .085 and can rest or move .065 units in one of eight directions. Contact is swept over the whole movement. A surface disappears on contact.

In light the body measures six bands at 64 bearings up to 2.2 units away. In darkness eight smell receptors around its rim measure a mixture of nine compounds. The two physical signatures have the same relation as in the [pretraining scenes](coincidence-design.md#a-common-physical-cause). The field starts empty. Release a pulse at each active surface's position just before it moves. The pulse becomes available at the next observation. Each pulse spreads with diffusivity .025 and fades at rate .28, independently of later movement, contact or slot replacement. Retain eight releases per slot, including empty ticks. A trail can remain after a surface has disappeared.

At a switch the alternate array begins with no earlier frames. Only the selected array, a pair of gain and injury readings from the last step, self velocity and fatigue enter the controller. The skin gives no material identity. No clock, launch information, distance, occupancy or motion of other surfaces crosses the boundary.

## What the body can learn

Freeze the eight paired [encoders](../results/coincidence/encoders/) trained on synchronized senses. Each takes four frames from its own array and returns a key with 12 components. At the next decision after a contact, write the key from the preceding decision and the signed effect clipped to [−1, 1]. Skip a write if the previous measurement was entirely blank. Store the last eight records. Read the same weighted average and match strength as in the [stationary test](coincidence-design.md#two-private-contacts).

The controller never sees the key coordinates. The two memory readings, contact readings, speed, fatigue, compressed peak intensity, change in bearing and projection of the body's own velocity on that bearing make up its nine inputs. The bearing is the first moment of intensity across all receptors with the mean removed, normalized with a floor of .0001. Light intensity and odor intensity are the lengths of each site's respective measurement vector. This common spatial convention is supplied. It can point between sources or toward an old trail.

Use a 24-unit recurrent state and a [regulator](../alife/neural/regulation.py) reading three recent input vectors and four previous concentrations every second tick. Keep accumulation, mutual inhibition and decay separate. The learned movement readout can mix a rest logit, propulsion bias and two sine and cosine harmonics about the measured bearing. It can learn either sign of any coefficient. The controller has 5,675 trainable parameters and 11,956 frozen parameters. Its initial private tensors occupy 6,197 bytes per individual in this implementation.

Train in light only for 1,000 updates. Use Adam at .002 with gradient limit one, 192 new lives per update and the [same actor-critic objective](../alife/learning/encounters.py) as before. Each gain contributes +1, each injury −1 and each active movement −.016. Train two secretions to report recent outcomes with coefficient .2. No target specifies a movement or how to respond to a change of sense. No motor training receives odor inputs. The unobserved field can be omitted in light-only training. Verify that the accelerated rollouts match the full engine. Use the last weights for seeds 167011 through 167079, adding 1,000 to each sensory seed.

## Pilot

A CPU check used eight subjects and four updates of 24 ticks with seed 167000. A second pilot used seed 167001, the first encoder pair and 450 updates in light. In 512 new lives from seed 167003, net in the second half was .560 in light and .469 in continuous darkness. A switch from light to odor at tick 48 gave .376 with intact memory alignment and .156 when odor coordinates were reflected. The reverse switch gave .563 and .272. Blocking recall throughout gave .023 after the light-to-odor switch. Neither pilot enters the main estimate. Keep the first encoder pair separate since it was used to develop the experiment.

## Comparisons

Draw 2,048 new lives per fit from seeds 167031 to 167038 in fit order. Reuse exogenous schedules and motor draws for all arms of a comparison. Keep all lives, including those without a contact. Use four 12-tick blocks per half. Count active steps, gains, injuries and net.

For each individual, independently choose a sign for each of the 12 odor coordinates. Use the same sign vector to transform all odor keys written and read for that life. This preserves all inner products within each sense. Before a switch, require identical actions and recorded outcomes. For sight alone and odor alone, require identical actions throughout. Every intervention keeps the learned motor and encoder parameters frozen.

**Primary result.** Mean net over ticks 48 through 95 after switching from sight to smell, with normal coordinates minus reflected coordinates. Pair first within the same life and average within each fit. Use descriptive 95% intervals from 32,768 resamples of the seven follow-up training fits with seed 167151. Show every actor and the first fit separately.

- Compare both senses individually and both switch directions. Block recall for a whole life in each. At the light-to-odor switch separately clear only the episodic store, including any pending record from the last visual decision. Leave other private state intact.
- Repeat the light-to-odor comparison if all effects reverse at tick 48, if there are ten surface slots, if all surfaces drift, and when only the most recent pulse remains. Also test a smaller body of radius .05 with 32 rays and three smell receptors. Keep the same learned weights.
- Report the progression after a switch. In the reversing condition contrast the first 12 dark decisions with the last 12. A drop in performance could indicate generalization from an obsolete experience.

Changes after the switch include the consequences of subsequent actions and learning. The test can attribute an initial difference to which associations the other sense can read. It cannot distinguish an inherited disposition from an independently learned one, establish transfer to arbitrary senses, or show that smell and vision developed together under natural selection.

## Replay supplement

[Keep the effects stable](https://26medias.github.io/artificial-life/inspect.html?record=nocturnal-dusk.json) · [Reverse the effects](https://26medias.github.io/artificial-life/inspect.html?record=nocturnal-reversal.json) · [Reproduce both histories](../examples/record_nocturnal.py)

After specifying the comparisons above, we chose the fifth of 256 extra CPU histories from seed 167173 and actor 167011 to illustrate a change in action and outcome. Both panels start with identical observations and actions. The right panel reflects some coordinates of its odor keys. Select a Light channel up to tick 47 and a Compound channel from tick 48 onward. The full field is available only to the observer.

- **44** — The body feels an injury.
- **48** — The lights go out. The only current surface has the same signature as the one that caused the injury. It has yet to leave a detectable trail. Releases of that material from five to eight ticks earlier supply 99.998% of the total concentration across the eight sites, measured before the logarithm. The left panel recalls −.898 and the right recalls −.004.
- **49** — The two bodies still sense the same mixture. The left moves. The right rests.
- **54** — The left receives no contact feedback. The right receives an injury in the stable world and a gain in the reversed world.

A separate check removes the matching releases once, at tick 48, leaving the other trail and future emissions intact. This reduces the left body's probability of moving at tick 49 from 83.11% to .13%. Its first movement in darkness comes at tick 51. It still receives no contact feedback through tick 54. In this history the old trail affects timing. The change in memory coordinates has a different effect on the outcome.

Run `python -m examples.record_nocturnal` from the repository root to repeat the intervention and write the two recordings to `runs/nocturnal-view`.
