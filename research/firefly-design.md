# Will a hungry creature approach a visitor that hurt it?

[Research log](README.md#114--will-a-hungry-creature-approach-a-visitor-that-hurt-it) · [What the animal learned in training](risk.md) · [Two visitors](visitors.md) · [Glossary](../GLOSSARY.md)

Imagine you are a light that can move around a pond. Once, you stung the animal that swam up to you. When you return, will that animal keep its distance? What if its energy is running out?

### Why test this?

In [a previous experiment](visitors.md), choosing between two visitors favored the one that gave food, especially for a hungry animal. That leaves a question about a player returning alone. Choosing the better of two options could coexist with approaching **either** one when hungry.

A pilot used Pip’s network, 197011, in ponds 87 through 118. We supplied the memory through contact feedback, then returned the light from six directions. At 65% health and 65% energy the swimmer reached the remembered feeder in all 192 cases and the remembered source of injury in none. At 22% energy it reached both in every case. It also reached an unfamiliar light. This pilot guided the settings. The test below separates the earlier experience from the later change in energy and includes seven other trained brains and fresh appearances.

### What we will change

1. Use the eight existing visual steering networks. Keep the development network 197011 separate. The follow-ups are 197017, 197029, 197037, 197049, 197061, 197071 and 197079. Use the same [pond body](../docs/pond-world.js) with ordinary movement limits and no other animals, automatic food, births or predators. Keep the body in the center until the return.
2. Present one light at touching distance on the right for one decision. Give one copy a harmless meal signal and the other an injury signal on the next decision, as the light disappears. Run seven decisions without the light in all, with current energy and health held at 65%. These are controlled histories. Preserve all neural state. Neither the contact nor its effect depends on a chosen movement.
3. Return the stationary light 2.2 units from the animal’s center. Use ponds 51001 through 51256, each with a different light signature. For the zero-based index `i`, set the return direction to `2π(i + 0.5) / 256`, one even sweep around the animal. Keep its starting heading to the right. Make copies at 22%, 35%, 50%, 65% and 85% energy, all with health at 65%. Release them for four seconds, up to 48 decisions. Count only the first touch.
4. Compare the same light, an unfamiliar light with a signature perpendicular to the original, and the original light with memory lookup disabled on the return. Do this for both histories at all five energy levels. Every network sees the same 256 sets of matched conditions. Keep every start. The network can observe light, contact feedback and its reserves. There is no input for the test condition, the visitor’s identity or a desired direction.

### What counts

The **primary comparison** is the percentage of returns ending in contact with the previously injuring light at 22% energy minus the percentage at 65%, with the original light and memory available in both. We predict a positive difference. Report each network’s paired outcomes and the equal-weight mean difference across the seven follow-ups. Use a descriptive 95% interval from resampling whole follow-up networks with replacement 32,768 times using NumPy generator seed 114095. Keep all directions together inside each training run.

Report all conditions. Secondary comparisons include the meal minus injury difference at each energy level, that difference with recall blocked or appearance changed, and the change in distance to the light after one second. The distance check helps distinguish traveling away from simply staying still. The light starts too far for this body to reach in a second.

A high contact rate after an injury would not, by itself, imply that the animal has forgotten the event, can identify a person, understands risk or feels trust. If an unfamiliar light produces similar behavior the result is compatible with a broader tendency to approach visible objects when hungry. These brains were trained in a world where even a dangerous contact could provide food. The test measures what they do when that history no longer holds.
