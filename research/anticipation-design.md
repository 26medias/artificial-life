# Do different forecasts of injury change how a body moves?

[Artificial Life](../README.md) · [Plan 46 in the research log](README.md#46--can-we-change-a-decision-by-swapping-what-two-animals-trust) · [Glossary of learning](../GLOSSARY.md#learning) · [Read the results](anticipation.md)

> An animal can predict injury and still fail to get out of the way. Here we let it move. By exchanging a few numbers between copies we can test whether what it learned to trust actually changes where it goes.

[The memory test](evidence.md) gave two individuals almost opposite expectations after six experiences. A moving body can choose which contacts it has and can use other parts of its brain. Can a trained actor use that memory to approach a helpful surface and avoid a harmful one when speed and appearance disagree? Can it gain more in free motion?

## One interchangeable part of a modular brain

Use the [mixed physical world](motion-design.md) from study 13. All bodies have the same panoramic image with 32 rays, tactile feedback, continuous calibrated speed channel and motor. Keep the sensory encoder and decoder, private plastic weights, attention, recurrent state, endocrine drive and separate decay, actor and critic. Change the contents of the three episodic recall channels in each visible direction.

- **Adaptive.** Load the corresponding adaptive sensory projection from study 45. Keep its weights fixed. Each body collects up to eight of its own contacts and keeps four running scores. It sees two outcome probabilities multiplied by match strength and the strength itself. The scores can change after each contact. There is no contact schedule in actor training.
- **Fixed.** Use the projection trained separately with equal head weights in study 45, keeping the weights equal during the lifetime as well.
- **Original.** Train the original hybrid from scratch with its ordinary eight-entry associative store. It has no preliminary encounter training.

The two projection conditions have 288 additional frozen parameters. All three have the same trainable parameter count and start with identical actor and sensory weights for a given seed. The original comparison tests a package of changes including extra experience and memory. The contrast between adaptive and fixed is the primary one. A separate intervention can change only the private scores given the same trained body and memories.

## Training

Use the eight [projection seeds](evidence-design.md#conflicting-histories-and-fresh-events) plus 1,000 for the corresponding movement runs, in order from 154011 through 154079. Give every actor 1,000 updates of 256 fresh lives of 96 ticks. Match scenes and action draws by seed, update and slot. Choices can change the actual contacts. Use the [same actor-critic objective](../alife/learning/encounters.py) as the hybrid with net gain minus injury and .004 per active movement. Maintain the auxiliary reconstruction and regulation losses. The two grounded drive outputs track recent gain and injury. No loss targets a policy choice, heading, cue, law or avoidance. Use CUDA graphs with the final weights. A timing check with 12 updates and seed 154001 is excluded.

## Two primary tests

**Unseen combinations after the same history.** Use the existing physical contact apparatus with the [two matched six-event histories](motion-design.md#which-rule-is-active-in-this-life). Keep the body still through six contacts six ticks apart, then leave eight empty ticks. Shuffle the events with the same permutation in each pair. Test both assignments of speeds and both signs. Return one surface at distance .75 in an independent direction. Allow 14 steps of free action. Measure contact probability for a beneficial combination minus that for an injurious one, separately under the two histories, for combinations absent from experience. Also report expected radial propulsion before the first move and the corresponding scores for familiar combinations. The return surface's actual effect is independent of the history and is invisible until contact. Only the first contact counts.

Use 1,024 pairs per training fit with seed 154101. The primary contrasts compare adaptive against fixed actors on the novel contact score in **each** history. Report results against the original architecture as well. With the adaptive actor, after the six contacts, (a) clear just the scores, (b) exchange just the scores between the paired histories, (c) suppress the three recall channels, (d) exchange the two outcome channels while preserving strength, and (e) suppress the internal concentrations and secretion for the return. Keep the remaining memory, recurrent state and body unchanged at the branch. This last test concerns expression at the time of decision. It cannot test whether regulation mattered earlier in life.

**Free movement.** Use 2,048 new unforced lives per fit per law with seed 154137. Run the normal 96 ticks under each law. The primary contrast is adaptive minus fixed in mean net gain, equally weighted over the two laws, including failed lives. Report gains, injuries and motor use separately. Repeat in worlds where all signs invert halfway through life, and under independent drift of the moving surfaces. In ordinary worlds repeat the adaptive actor with recall suppressed throughout life or internal regulation suppressed throughout life. These changes can alter exposure as well as decision making.

Report individual fits and descriptive 95% intervals from 32,768 paired bootstrap draws of the eight training indices with seed 154151. Aggregate all observations inside a fit first. These actors share a calibration of speed across their senses and a familiar family of outcome laws. Moving away can prevent an injury here. It cannot establish an emotional experience or general threat recognition.
