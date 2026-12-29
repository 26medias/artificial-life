# Can a neighbor change a response without blocking the view?

[What the animal sees](../README.md#inside-pips-brain) · [Reading the numbers](../GLOSSARY.md#numbers) · [The effect of time before a bite](second-chances.md)

When another swimmer moves in front of the biter, the eye sees that swimmer instead. That part follows from the optics we wrote. Here is the harder question. If the other swimmer moves aside and **all the light from the biter reaches the same receptors again**, does it matter how far aside it moves?

## What gave us the idea

We looked at the next stroke in pond 87, 17 seconds in. This is the swimmer Pip, on the first stroke of the second charge. We added a new swimmer, Moss. We tried several distances and angles. With Moss directly in front, removing the biter changed nothing about the steering request. That also checked that no hidden label was getting through the eye.

Then we held Moss 1.4 units from Pip and moved it around a circle. At 22.5° and 67.5° from the biter, the same three directions picked up the biter’s surface. Pip’s request pointed toward the biter in the first case and away in the second. But moving Moss could change the request even in an empty pond. To check that possibility we kept each placement of Moss and removed just the biter. The change to the request was about 0.17 at the narrower angle and 0.46 at the wider one. It varied with the side. These are selected examples.

## What we will test

This plan precedes measurements on ponds 45001–45256. Use all eight final swimming networks. Keep Pip (197011) separate and give the other seven equal weight. Use the standard isolated bite with four seconds of quiet **before** the bite. Measure the very first decision on return. This differs from the illustration, where the predator has already spent a second aiming at a freely moving swimmer. The isolated start keeps the animal at the center, the attacker at a known distance and other surfaces out of the way.

Each animal gets exactly the same previous sights, contact record, needs, signals and current biter in all conditions. The brain has never touched a neighbor. At the return show it one other swimmer, with the ordinary surface for this pond, at a distance of 1.4 units. Only the current image changes. Use the following arrangements.

- **In front** puts the neighbor directly between the animal and the biter.
- **Near** puts the neighbor four eye directions (22.5°) to either side of the biter.
- **Wide** puts it twelve directions (67.5°) to either side.
- **Alone** leaves the neighbor out.

For each arrangement compute the very same decision again with the biter absent from the optical scene. Leave the earlier experiences intact. Use the actual continuous request to the muscles, including the relative strengths of every direction of movement. Keep the body still during each comparison. No contact or future reward enters this measurement.

## Checks before looking at results

1. With the neighbor directly in front, removing the biter must leave the entire sensory image and steering request unchanged. Treat any violation as a failed control.
2. For every near and wide pair, check that the biter supplies the very same six light values on exactly the same receptors as when it is alone. Check that the neighbor’s light also matches after rotating the receptor indices by the known offset. Neither neighbor should cover part of the biter. The hidden surface identifiers used for these checks must stay outside the network.
3. Include every pond. If geometry, matching or a control fails, investigate and report it before interpreting the comparison.

## What would count as a difference?

Measure the length of the difference between the requests with and without the biter. Zero means exactly the same request. Two would mean full strength in opposite directions. The **primary prediction** is a larger change at the wide angle than at the near angle. Average both sides of the biter within each pond, then ponds within each brain. Report the seven differences, their mean, signs and a descriptive 95% interval over 32,768 bootstrap samples of whole networks with replacement, NumPy default generator seed 364021. The interval holds the tested ponds fixed.

Also report how much of the request points directly away from the biter in each arrangement, how often this component changes sign from negative at the narrow angle to positive at the wide one and vice versa, and how much of the steering network’s attention lands on directions lit by the biter. Compare against the biter alone. A small attention weight need not imply a small causal effect. An object can change how its neighbors are encoded. The removal test measures the combined effect of all paths through the network.

These are tests of a single movement request. A body has inertia, and another animal can also physically intercept the biter. Escape, social recognition, cooperation and use of the neighbor as cover remain separate questions.
