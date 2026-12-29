# Do residents travel together when they can see each other?

[Artificial Life](../README.md) · [Plan 62 in the research log](README.md#62--can-animals-form-an-apparent-flock-without-ever-meeting) · [Glossary of experiments](../GLOSSARY.md#experiments) · [Read the results](neighbors.md)

> Several animals move in the same direction. Are they reacting to one another, or to something drifting past all of them? Simulations let us overlay paths from separate worlds whose occupants could never have met.

The [population study](residents.md) rewarded individual contact outcomes and charged for movement. No optimization target specified where another resident should be, how far away it should stay or which direction it should travel. We can ask if the learned response to ordinary images brings bodies together and keeps them moving in the same direction.

This study was planned after the competition results. It uses the existing eight population-trained motors that had visible neighbors and the eight earlier versions trained alone. Each retains a temporal eye, recurrent state, private contact memory and internal signals. The weights stay fixed and newborns start with empty memories. This tests an outcome of training, with no new selection on movement.

## Free movement

For each starting actor, use 128 new worlds for 384 ticks, seeds 172031 through 172038 in actor order. Start each comparison with the same eight founders and the same drifting surfaces. Preserve the shared resource lottery, birth, death and replacement. Run the population-trained policy with visible, dark and transparent residents. Run the earlier policy with visible and transparent residents. Visible residents reflect six bands, dark bodies block light and transparent bodies leave rays unchanged. All bodies compete for the same resources in every case.

Use positions immediately before each step from tick 32 through 383. Measure movement over that step. Only residents aged at least 25 ticks count as adults. The population totals include all ages from tick zero.

**Primary outcome** is the change in local alignment above chance when the population-trained motor goes from transparent to visible residents. Use the cosine between movement directions for each pair of moving adults less than .65 units apart on the periodic surface. Subtract the mean cosine of all moving adult pairs in that world at that instant. This is the expected similarity if those headings were randomly reassigned among the movers. Pool by the number of eligible local pairs within an actor. Rest carries no direction.

Also measure the fraction of all adult pairs within .65, mean nearest adult distance and the fraction of adult pairs closer than one body diameter. Bodies are soft and can overlap. Count a window of joint travel only if the **same individuals** stay within .65 of each other at all 12 successive positions, each moves a net distance of at least six full steps over that window, and every pair's net directions have cosine at least .8. Record windows and worlds with a traveling pair and with a trio meeting all three pair tests. Windows overlap. Count resident ticks, births, deaths, gains, injuries, moves and extinctions independently of these movement measures.

## Change the motion seen by one observer

Shared resources can draw animals in the same direction. Probe the controller once every 16 ticks from tick 32, before committing its next decision. For each adult choose its nearest other adult. Include it if the center distance is positive and less than .65 and that neighbor has moved a net distance of at least half a full step since three ticks ago. Do not filter on whether a ray actually saw it. Identities are available to the experimenter only.

Hold the current view, all body signals, the observer's path, private memory outside the three stored images, and every other surface fixed. Render those three images again after reflecting the chosen neighbor's previous positions through its current position on the torus. This reverses the apparent recent displacement. It may also change occlusion or produce a history that would be unlikely under the original controller. Never write this change back to a living population. Recasting the unmodified history must reproduce the recorded images. A transparent neighbor must have no effect.

Compare the ordinary and altered action distributions. Project their difference in expected movement, in full steps, onto the component of the neighbor's unit travel direction perpendicular to the current line of sight. Positive values indicate steering with lateral motion. Also report projection onto the full travel direction, total variation between action distributions and how often the greedy choice changes. This is a local test of a visual cue. A changed decision alone does not establish tracking.

## Evidence

Report every actor. Keep the development actor separate. Use matched resamples of seven starting actors, keeping all conditions and worlds together within an actor. Use 32,768 draws with seed 172151 for descriptive pointwise 95% intervals. A small pilot with seed 172001 checks the measurement code and stays outside the estimates.

Look for a consistent combination of local alignment, sustained travel in groups and steering with a neighbor's motion. Report any conflict between these measures. Even strong evidence of following would leave open whether it improves survival. Changing optics affects other decisions too.
