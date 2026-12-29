# Can individuals travel together without ever sharing a world?

[Artificial Life](../README.md) · [Plan 62 in the research log](README.md#62--can-animals-form-an-apparent-flock-without-ever-meeting) · [Glossary of experiments](../GLOSSARY.md#experiments) · [Read the results](neighbors.md)

> Several animals move in the same direction. Are they reacting to one another, or to something drifting past all of them? Simulations let us overlay paths from separate worlds whose occupants could never have met.

A [pilot and early runs](neighbors-design.md) produced aligned travel with transparent residents. In that condition residents still compete, consume surfaces and reproduce close to their parents. We need a control in which two bodies cannot affect one another in any way. This follow-up was specified after seeing those early results.

## Separate lives

Use the eight [visible population-trained policies](residents.md), 128 groups of eight independent worlds per policy, one body per world. The only slot is occupied from the start. Keep the physiology, local eye, drifting surfaces, movement costs and sampled motor actions. Each world has private stocks and can lose its resident. No births are possible. Run 224 ticks and measure from tick 32. Use seeds 172201 through 172208.

All eight worlds within a group have the same proposed surfaces, optical noise on the surfaces, material properties, turnover and release draws. Founder positions and motor draws are separate. Each harvest removes a surface only in the world where it occurs. Actual scenes can diverge. Repeat every life with all four consequences reversed, preserving the proposed scenes, locations and random draws. The controller cannot read a consequence before contact.

## Overlay the recorded paths

1. **Common proposals.** Combine the eight paths with the same schedule and material effects. Repeat with all effects reversed.
2. **Independent proposals.** Group each path with seven paths from different schedules. Shift the group index of slot `i` by `i` modulo 128, separately in both runs.
3. **Mixed consequences.** Combine four ordinary and four reversed lives under the same proposals. Repeat with the choices exchanged.

Each comparison uses the very same paths exactly once. Only the assignment to recording groups changes. Apply the [adult travel measures](neighbors-design.md) to each overlay using new, distinct trace IDs and preserving any death. Pool the counts of the two overlays per condition before computing ratios.

The primary contrast is local alignment above chance for common minus independent proposals. A positive difference would show that a common material environment alone can induce apparent alignment in these bodies. Compare the common and mixed overlays secondarily. The mixed overlay has 16 cross-effect pairs out of 28 possible pairs before death. It measures partial disruption of the shared relationship between appearance and outcome.

Report all eight policies, keeping the development actor separate. Compute pointwise 95% intervals over seven whole follow-up actors with 32,768 matched resamples and seed 172251. Test changes in close encounters, moving pairs and sustained trios separately. Verify that every overlay conserves individual adult time and every step taken while adult.

The control tests sufficiency in isolated worlds with private stocks. It cannot quantify what fraction of the live population result comes from shared resources.
