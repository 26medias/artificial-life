# Can changing how long a memory lasts help a moving body recover?

[Artificial Life](../README.md) · [Plan 48 in the research log](README.md#48--does-forgetting-still-help-when-the-animal-picks-its-own-meals) · [Glossary of learning](../GLOSSARY.md#learning) · [Read the results](relearning.md)

> After a sudden change, an animal might need to taste an old favorite again to discover that it is harmful. In a moving body, a habit of avoiding some materials changes the evidence available to its memory.

In [the retention test](revision-design.md) every individual received the same contacts. A mobile individual can prevent the very experience that would teach it a formerly harmful surface is now safe. Test whether the change in memory transfers to freely chosen movement.

## Independent training, then assembly

Take each of the eight adaptive actors from [study 46](anticipation-design.md) and the corresponding three regulators from [study 47](revision-design.md). Both already use the same frozen sensory projection. Use the leaky, direct and tied versions from the first tick of life. Include the original actor whose scores persist, plus the best constant pair and the best programmed surprise response selected on the separate calibration streams of study 47. No parameter changes when we put the parts together. There is no calibration using movement data.

Each sensed contact writes a record. Where several surfaces touch at once, use the existing skin's mean reading and the fraction of its feedback in each outcome category. Count all gains and injuries in the physical ledger. The clock for the new memory advances once per tick with feedback. The actor's existing recurrent state, internal signals, sensory reconstruction, private plastic map and action selection continue on their own clocks.

## One life, three futures

Use 1,024 new worlds from seed 156137 with the [ordinary moving surfaces](motion-design.md) and starting rules based on material or motion. Extend the 96 ticks used in actor training to 384. Every twelve ticks a new surface starts toward the body from a random direction. Its position at release depends on earlier choices. At tick 192, branch each ongoing life into three copies. Leave the world unchanged, reverse every sign or change to the other rule using its independently drawn assignment. Apply the change even to surfaces already present. Keep previously experienced feedback and all memories intact. On the first move after branching all three bodies must still receive identical measurements and make identical choices.

Match the material palette, assignment, speeds, release directions and uniform motor draws across all comparisons. Within a life, actions determine the resulting trajectory and the available contacts. A goal of this test is to see whether useful predictions in a controlled stream remain useful on a different distribution of experience.

## Measurements

The primary outcome is **net return over the final 192 ticks**, counting one per gain, minus one per injury and minus .004 per active movement. Compare leaky regulation with the original persistent memory, equally weighting the four changed conditions. Report the two stable conditions separately. Compare all six versions in each world. Separate gains, injuries and movement and include lives with no contact. Examine totals for every 48-tick block. A large effect late in life may be invisible in a short test.

Measure memory on a common sample as well. Before the final move of each 48-tick block, after the body has processed the previous tick's contact, read its memory on sixteen independent noisy measurements from the same world. All versions face exactly the same queries in a world. Score mean negative log probability of the actual outcome under the then-current rule. No query or answer enters the actor. This measures forecasts on a common distribution regardless of the contacts an actor chooses to make. It cannot identify a causal pathway from error to a specific movement.

Archive block counts per life and mean probe losses per life rounded to one part in a million. Average over lives and then pair the eight sets of independently trained parameters. Use 32,768 paired bootstrap resamples of fit indices with seed 156151 for descriptive 95% intervals. Use the full set of final policies and publish failures of transfer. The first movement and retention fits were already available when this test was designed. No coupled lives had been run. This is a test within a particular family of encounters. It supplies a way to change the world and a motor for moving. There is no rule for choosing a safe direction and no survival or reproduction during these trials.
