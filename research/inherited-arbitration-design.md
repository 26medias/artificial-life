# Does inheriting a learned gate help a lineage persist?

[Artificial Life](../README.md) · [Plan 64 in the research log](README.md#64--can-an-animal-learn-when-to-trust-its-nose) · [Glossary of brains and memory](../GLOSSARY.md#brains-and-memory) · [Read the results](arbitration.md)

> One part of a brain uses odors to recall what happened in daylight. Another proposes a move without making that link. A third part decides how much each proposal counts. Does it learn when an otherwise useful skill is unreliable?

A body that used every learned sight–smell association [often spent more energy than its competitor](night-cost.md). After seeing early development logs from the [gate training experiment](arbitration-design.md), before any held-out gate scores, we specified a longer competition. It tests the difference between using a map selectively and ignoring it for movement.

## Inheritance and alternatives

Use the same eight motors and the last gate weights from each 400-update fit. A founder's inherited type determines how two private motor proposals are mixed. Every body still forms its own sensory link and can directly remember chemical contacts. No type pays extra for computation. The gate trained across sparse and crowded habitats. Only the day and night cycle in a crowd is tested here.

- **Primary comparison.** The pool gate competes with weight zero. A positive advantage would support the usefulness of allowing a trained regulator to act on the link in a population. A tie could occur if regulation largely suppresses its use.
- Compare the same gate with weight one. This estimates the advantage over unrestricted use.
- Compare the same gate with a constant equal to its mean night weight in the independent crowded calibration worlds. This allows the alternative to use a typical weight for this habitat without responding to individual histories.
- Compare the pool gate with the direct gate. Both use three frames and recurrent motor signals. Only one accumulates four additional concentrations and feeds them back into secretion.

Body state, contact records, neural activity, concentrations, smell wiring and acquired maps start afresh at birth. A child keeps only its parent's choice among the two competing policies. This is selection on pre-existing alternatives with no mutation. Survival and reproduction are determined by the simulated habitat. The short-term score used during offline reinforcement learning does not reward an organism or its descendants during competition.

## Measurements

Use [the same competitive habitat](daylight-design.md) with 128 worlds for each motor (seeds 174801–174808). Each starts with four founders of each type, with space for sixteen bodies. Repeat with types exchanged between founders. Use the same initial conditions and random streams across the four comparisons. Check that events match for the entire first day up to the founder exchange.

Measure first minus second time lived, divided by their sum within each world, at ticks 48, 96, 192, 384 and 768. Include extinct populations. The last census is primary. Average across worlds and both assignments before comparing starting motors. Report night activity, gain, harm, weight and mean change in action probabilities from using the gate. Group all decisions by inherited type. Analyze separately from the 96-tick return study.

Report the development motor separately and use 32,768 paired resamples of the seven other starting motors with seed 174851 for descriptive pointwise 95% intervals. A share above one half when playing another policy does not imply better outcomes in a population of a single type.
