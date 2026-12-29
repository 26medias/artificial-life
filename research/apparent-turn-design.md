# Can a false turn spread through a moving group?

[Artificial Life](../README.md) · [Plan 65 in the research log](README.md#65--what-makes-a-flock-form) · [Glossary of evolution](../GLOSSARY.md#evolution) · [Read the results](pressures.md)

> A grazer needs energy and can also be caught by a hunter. We give fourteen grazers one shared way of steering and select groups for time alive. Separately we watch for a traveling flock when the hunter is gone.

This follow-up was specified after the first two of eight [survival searches](pressures-design.md) showed sustained close travel that disappeared when the motion of other bodies was scrambled. Scrambling every observed velocity for a whole episode can disrupt many behaviors. Here the only initial difference is **one body's apparent velocity at one decision**.

## Change an optical measurement

Use 256 additional worlds per matched search, seeds 175501–175508. Take the 14 bodies selected under the two simultaneous risks and move them for 96 ticks on the same changing ground. The hunter is absent and the census is fixed. Use eight contact correction passes. Use every group, even if dispersed, stationary on average or out of alignment.

Take body zero, designated before motion. Make two copies of the same state. In the optics of all the other bodies, rotate the apparent velocity of body zero by +.30 radians in one copy and −.30 in the other. Only rays that would actually see it can change. Size, material, position and physical motion of body zero stay the same. Its own receptors exclude its image. Keep the disturbances identical. Check that only the measured velocity channels differ at the intervention and that the source and all peers that cannot see it issue identical commands in both copies. Physical displacements after contact could already differ.

At the same checkpoint, separately replace the steering weights in every body with either the capture-only or the starvation-only solution. Use the identical intervention to compare reactions to the same scenes. All three networks are memoryless. This tests a reaction to an existing group, including scenes a replacement controller might never create itself.

## Measure a signed response

Write **n** for the unit vector perpendicular to the true heading of body zero at the intervention, pointing toward the positive rotation. Project the difference between each recipient's unit propulsion directions in the two copies onto **n**. Divide by twice the sine of .30. This would be one if a receiver reproduced the two displayed headings exactly. A value near zero can arise through no change or cancellation. A negative value indicates an average change against the imposed turn. Use propulsion after steering and noise and before any displacement correction.

The primary outcome is the **first-step mean signed response** for the controller from both risks over **all 13 other bodies**, averaged within world and then within search. Also report the magnitude of the vector difference on the same scale. Compare the three controllers on the same scenes. No threshold on prior group behavior or number of receivers enters this measurement.

Keep the controller from both risks in both copies and restore the usual optics after the single measurement. Continue to 32 steps from the intervention. Repeat from the same first step with optical returns from peers blanked for the remaining 31 steps. Leave ground sampling and collisions active. Measure at steps 1, 2, 4, 8, 16 and 32. Keep the subsets fixed from the initial intervention. Report separate responses for those who could see the source, those who could not, and the source itself. Average each subset over its bodies across all worlds within a search. Include subset sizes. An effect on a body without initial visual contact demonstrates propagation. It may pass through multiple physical and sensory channels. Loss of an effect with later optics blanked can also reflect changes to overall group motion.

Report the two searches that motivated this test separately. For the other six use equal search weights and pointwise descriptive 95% intervals from 32,768 paired resamples with seed 175551. This measures a response to an apparent turn. The [original comparison](pressures-design.md) separately measures natural geometry and time alive. A positive response on its own cannot establish either sustained travel or a survival advantage.
