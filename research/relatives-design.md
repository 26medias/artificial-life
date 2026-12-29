# Can close relatives still coordinate when their steering differs?

[Artificial Life](../README.md) · [Plan 82 in the research log](README.md#82--is-it-easier-to-travel-with-copies-of-yourself-than-with-relatives) · [Glossary of evolution](../GLOSSARY.md#evolution) · [Read the results](relatives.md)

> A family of swimmers can share most of its steering habits and still have small differences between individuals. To isolate those differences we compare groups of relatives with groups made from copies of one relative at a time.

The [population experiment](turnover.md) found less group travel in descendants than in copies of the same founding families. We had changed two things together. The network of a particular descendant may produce less coordination even if all its companions share that network. Or a group may coordinate less because different individuals have different responses.

Use the previous histories as a fixed source of inherited networks. We have seen those results. This design precedes the new trials. It estimates the effect of assembling groups from those networks. It cannot determine why they became common or whether their differences matter during reproduction.

## One family at a time

Use every population with exactly one founding family still present after 8,192 decisions. Identify them from the whole final census before sampling. Use the same random ordering of survivors as the [previous test](turnover-design.md#test-at-fixed-density-on-new-ground), cycling when fewer than 14 remain. Retain the 14 selected networks in that order.

In the seven follow-up blocks, 453 of 896 starting worlds qualify under mutation and lethal pursuit. Compare with the 301 qualifying worlds with mutation and harmless contact, and 437 with exact copying and lethal pursuit. Report the calibration hunter separately. These subsets differ in who survived. Comparisons of selection histories are descriptive. The grouping intervention within a family uses exactly the same survivors on each side.

Give each family 14 fresh trials. Compare three ways to assign steering to a group of 14 new bodies.

- **Relatives.** Use all 14 inherited networks on every trial. Shift the assignment cyclically by one place between trials.
- **Copies.** On trial number `i` give every body the network of individual `i`. Use each selected individual once as the source of a whole group.
- **Founder.** Use the single represented founder's original network for every body in every trial.

Each inherited network therefore steers 14 bodies in both the relatives and copies conditions and occupies each starting slot once in each condition. Repeated individuals count once per sample position. Each trial has its own start and disturbances, matched between the three assignments. No individual network sees every arrangement of starting positions. In the exact copying treatment the three tests must agree down to the recorded trajectories.

## Two outcomes on fresh ground

Use 14 trials per each of 128 original world indices, in world-major order with seeds 191101 through 191108 in hunter order. Keep unused starts in the stream so that which worlds qualified cannot change another world's starts. Use 191001 for implementation checks. Keep the same ground, concentration of resources, steering architecture, optics, .018 energy cost, eight collision corrections and previously fitted pursuit networks. No body sees its family, assignment or the group measurements. No reproduction, learning or further mutation occurs in testing.

Measure [close travel](pressures-design.md#score-movement-independently-of-survival) for the last 96 of 192 steps without a hunter or deaths. Test survival over 192 steps separately with a lethal hunter and starvation, including after harmless selection. Report components of close travel, longer runs, the stricter connectivity criterion, food and deaths by cause. In this test the only difference within a matched trial is the assignment of steering weights.

**Primary contrast.** For descendants selected with mutation and lethal pursuit, subtract the close travel fraction of copies from that of relatives. A negative difference would show a cost of mixed responses in this test. Subtract founder performance from copies to measure how the travel of uniform groups changed. Check that the two changes sum to the total relatives minus founder contrast. Repeat the decomposition for time alive and after harmless contact. Show the three individual levels in each case. Where the two differences have opposite signs, avoid describing either as a fraction of the total.

Average across 14 trials per family, then equally across qualifying families within each hunter block. Give the seven follow-up blocks equal weight. Use 32,768 resamples of whole matched blocks, seed 191201, for descriptive pointwise 95% intervals. There is no random sampling of new evolutionary histories here. Report all blocks and the numbers of qualifying worlds. A gain in survival with less group travel would still leave open which sensory and motor changes improved survival.
