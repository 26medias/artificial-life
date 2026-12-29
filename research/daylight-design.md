# Does the ability to learn a link between senses help a lineage persist?

[Artificial Life](../README.md) · [Plan 63 in the research log](README.md#63--does-learning-to-connect-sight-and-smell-help-a-family-survive) · [Glossary of evolution](../GLOSSARY.md#evolution) · [Read the results](daylight.md)

> Imagine learning to recognize a meal by smell during the day and relying on that skill at night. In a crowd, a mix of different odors can be misleading. Families with and without this ability compete over several days.

In [individual trials](twilight.md), eight motors trained to move in light could consult past visual memories through smell. Their bodies learned a private mapping between two receptor arrays. The benefit reversed when all materials drifted freely. Can the ability to form this association spread when other bodies live in the same habitat?

## Community

Use the [population habitat](residents.md) with eight founders, sixteen slots and forty drifting surfaces on a 5 by 5 torus. Each contact can transfer energy or cause injury. Surfaces are used up by the first body to reach them. Keep the same life cycle, physical rates, speed limits, basal cost and .016 movement cost. No extra charge for the ability to learn.

Run eight cycles of 48 light ticks followed by 48 dark ticks, 768 ticks total. An organism can live at most 250 ticks and a child can enter at any time. Its eye receives 64 occluded spectral readings in light, including reflected light from other residents. With no light the visual array is unavailable.

Eight sites on the body always sense a mixture of nine chemical channels. Surface releases have total mass one per tick, and every living resident releases .05 from its own coating. The field includes the observer's own trail. Keep the last seven releases, the longest history at this diffusion rate with a unique periodic image. A separate condition keeps only the latest one. Each newborn gets a fresh random permutation of the nine chemical inputs. It keeps that wiring for life.

## What passes to a child?

The controller uses the [previously trained motors](nocturnal.md) without any additional training. In light the movement system reads the intensity direction and recalled outcomes from the visual input. In the dark it reads them from the chemical input. This switch, the ring geometry and the private update rule are designed. The controller has recurrent state, a neural regulator with four decaying concentrations and eight episodic records. The recent history and learned synapses belong to one individual.

One lineage is capable of associating a pooled odor with the simultaneous pooled spectrum. Each individual's 54 synapses begin at zero. Four-frame averages drive a normalized delta rule at rate .1. In darkness the body uses its prediction of the missing visual pattern to consult visual records. It can also match its odor to previous odor records directly.

The other lineage has the same motor and memory, with the learning rate set to zero. It can form odor memories in the dark, but an odor cannot retrieve a specific visual episode. A third treatment leaves learning active in both lineages and cycles the six predicted visual coordinates by one in the second lineage. This preserves the length of the prediction while disrupting which pattern it addresses.

Children inherit a parent's controller type without mutation. A newborn inherits none of the parent's wiring, recorded events, sensory history, neural activations or acquired associations. We are testing sorting of existing types, with no search for new genes.

## Comparisons and checks

For each of eight starting controllers, run 128 worlds with four founders of each type. Repeat with the assignment exchanged, keeping starting positions and random streams. Compare the working link with zero learning and separately with the scrambled readout. Repeat the comparison to zero learning with the short chemical history. Also run two populations that use a single type throughout, one capable of acquiring the link and one with zero learning.

**Primary comparison** uses the standard seven releases. At tick 768, take each lineage's total time lived in a world. Divide the difference, working link minus zero learning, by their sum. Average over both initial assignments, then worlds, then controllers. Count all worlds including those where both lineages die out. Positive values favor learning. A share of time lived is one half plus half this contrast.

Record the same measurements at 48, 96, 192 and 384 ticks. Separate light and dark activity. Check lineage energy budgets, replacement, label inheritance and fresh memories at birth. All conditions must give identical first daylight counts up to label exchange. At every dusk, use a copy of the first lineage's inputs to erase only its private association matrix for that decision. Compare action probabilities, the most likely choice and recalled value without advancing the simulation. This probe measures use of the link, independently of the competition result.

Use seeds 173031 through 173038 in starting controller order. Keep the first motor separate because it was used in development. Use 32,768 whole-controller resamples of the other seven with seed 173151 for pointwise 95% intervals. All comparisons stay paired within a starting controller. Software pilots use only the development motor and seed 173001. They stay outside the estimates.
