# Does seeing other bodies during learning help a lineage compete?

[Artificial Life](../README.md) · [Plan 56 in the research log](README.md#56--does-training-with-visible-neighbors-help-in-a-crowd) · [Glossary of evolution](../GLOSSARY.md#evolution) · [Read the results](residents.md)

> Neighbors can be moving shapes or dark gaps that block the view. We can train brains in either kind of crowd and then let families compete. An advantage could come from being used to the view at test.

[Learning in a population](../FRAMEWORK.md#learn-from-a-population-as-it-lives) · [Training](../alife/experiments/residents.py) · [Optical controls](../alife/habitats/retina.py)

After the original measurements we specified a [follow-up with repeated training under both test conditions](specialization-design.md).

In the [first competition](competition-design.md), residents entered a common habitat after separate training in individual worlds. Here the population is also where the shared policy trains. A body can be born midway through training, grow up sensing other residents and learn from the surfaces those residents leave behind.

Does seeing the other residents while learning affect competition when all descendants have ordinary eyes? When an organism can see others, its view may also contain less information about more distant surfaces. Separate these effects.

## What changes during training

Use the [same physical community](competition-design.md#what-changes) with free drift, side five, 40 surface slots, eight founders and capacity 16. Every actor gets six optical bands on all 64 rays with reach 2.2, then its own contact feedback, motion and fatigue. The four-frame image encoder stays fixed. Residents have the same visible coating within each world. A different coating is drawn in each world. They are soft bodies and can overlap.

Train four policies per seed.

| Training | Starting actor | When another body is the nearest surface |
|---|---|---|
| Visible | Trained alone | Its coating supplies the six readings |
| Dark | Same trained actor | All six readings are zero, the body still blocks the ray |
| Transparent | Same trained actor | Light passes through that body |
| Fresh | Initial random actor | Its coating supplies the six readings |

The first three start from the same [controller trained in isolation](escape-design.md). The last starts from that actor's original initialization with the same trained eye. The original actor had 1,000 extra updates before population training. The fresh condition tests the value of retaining that earlier training under a fixed budget of new experience. It cannot establish efficiency at equal total training cost. No private memories are imported.

Each update uses 12 new worlds and 96 ticks of the [engine](../alife/core/runtime.py), including births, deaths, private adaptation and ordinary competition. Train for 500 updates with Adam at .002, gradient norm limit one, discount .97, advantage trace .90, critic weight .25 and entropy weight .002. Maximize gain minus injury and .016 per active movement. Train two secretions to report recent contacts at weight .2 as in the earlier actor. The other two have no assigned meaning. Basal costs, reproduction and illness affect the physical outcome. Neither births nor social motion supply a reward.

Credit each reward to the individual alive for the decision. Stop return estimates at death and use a zero final value at the 96-tick boundary. Normalize losses over occupied decisions. Require continuity of the individual when forming two-tick training targets for the regulator. A newborn receives the common policy with fresh private state. Adam updates the shared weights between training populations. This is a training process distinct from inheritance in the later competition.

Use seeds 164011, 164017, 164029, 164037, 164049, 164061, 164071 and 164079 with initial actors indexed by subtracting 3,000. The four runs per seed get the same initial fields and draws by tick, slot, stream path and request index. Experiences can diverge as soon as the first action changes. Keep the last weights regardless of return. Report training curves and final activity, gains, harm, population size and turnover.

## Pilots

Three updates of a small execution check used three worlds, two founders, four slots and eight ticks with seed 164001. Two 200-update pilots used the main geometry, seed 164001 and the first image encoder. In the last 20 updates, the actor with no previous movement training used active propulsion on 1.58% of living decisions, earned −.00027 net per decision and produced 3.76 births per world. Starting from the first isolated actor, the same training gave 28.0% propulsion, .00238 net and 4.55 births. These runs motivated keeping both starting conditions. They are excluded from the fits. Report results using the first source actor separately from the seven follow-ups.

## Competition and controls

Freeze each trained policy. Use 128 new worlds per fit with seeds 164101 through 164108 in fit order. Follow 1,000 ticks at the training movement cost. Use the [same census, inheritance, balance checks and paired founder assignments](competition-design.md#matched-founders-and-controls) as before. Each resident inherits the entire choice of actor. A pair's two actors use the same eye encoder, action draws by slot and *ordinary visible bodies* throughout the competition. The inherited selector stays out of the actor inputs.

1. Pair the visible-trained policy separately with the dark-trained policy, the transparent-trained policy, the fresh-start policy and the earlier actor without any population training. Four founders carry each controller. Repeat with the assignments exchanged.
2. For each of the five policies run a population with only that policy and ordinary optics. The founder labels now have no consequences. Include extinct worlds in every mean.
3. In a single-policy population change ordinary optics to dark and transparent for the visible-trained policy. Also restore dark optics to the dark-trained policy and transparent optics to the transparent-trained policy. This separates performance with familiar optics from a change of sensor at evaluation.

**Primary contrast.** In mixed worlds, subtract the number of ticks lived by descendants and founders with dark training from the number lived by those with visible training. Divide by the sum within each world, average the matched founder assignments and then average across worlds. The two training conditions share physical occlusion. The contrast asks about learning with the reflected light available. Dark bodies may still leave visible holes. Applying a common eye at evaluation could disadvantage a policy used to other optics.

Also report the identical contrast against each other actor. Compare single-policy resident ticks, births, effort, gain, injuries and extinctions with ordinary and training optics. Resample the seven follow-up fits together with all their conditions 32,768 times using seed 164151. Give descriptive percentile intervals. A competitive advantage alone would not establish cooperation, flocking or explicit recognition of other organisms.
