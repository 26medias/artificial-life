# Can a body find its way back between grid points?

[Artificial Life](../README.md) · [Plan 99 in the research log](README.md#99--can-an-animal-find-food-again-when-it-can-land-anywhere) · [Glossary of worlds and bodies](../GLOSSARY.md#worlds-and-bodies) · [Read the results](wayfinding.md)

> On a grid a creature can step back onto exactly the same spot. On open ground a small disturbance can leave it nearby with a slightly different sensation. We ask how often it can keep two nutrients supplied when there are no fixed squares.

In the [exploration experiment](exploration-design.md) a movement on a plane takes the body from one cell center to another. The sensory record for a position can match almost exactly on return. What happens when the same fitted regulator and the same empty memory enter a continuous space? Does it help if the sensation tracks the actual position?

Specify this before running these habitats. The first development regulator has already been examined on the earlier plane, volume and network. The next regulator is in training. Use development fit 217101 for implementation and show it separately. Keep all eleven later fits 217102–217112 in their original order. No fitting or selection on the continuous worlds.

## Two bodies in a continuous field

Use a periodic square of side five and a periodic cube of side three. Draw positions independently within each world. Each of two nutrient sources occupies a disc or ball of radius .5. Draw the first center uniformly. Draw the second by adding a displacement with each coordinate uniform between −.5 and .5, then offset one uniformly chosen axis by half the side length. Wrap periodically. This keeps centers at least one unit apart. Use a uniform initial body position, even if already in a source.

The body can move .75 units in either direction along each of a set of orthogonal axes. Rotate the axes at the start of each life, permute the motor commands and keep that wiring fixed. Use four motors on the plane and six in the volume. In **steady** movement every command generates the same displacement throughout life. In **disturbed** movement add an independent uniform displacement in [−1/16, 1/16) to each component every step. Quantize the initial geometry, the fixed displacements and the disturbances at 1/65,536 unit for exact physical replay. Positions are free to cross cell boundaries. No movement snaps to a sensory sample.

Count an intake if the body begins outside the nutrient radius and intersects it at any instant during the movement. Starting inside does not yield a second intake on departure. One movement can touch both nutrients. Consume 1/16 of both reserves as in the [feeding experiment](sustenance.md), then refill the corresponding reserves. No deaths or replenishment delay. The movement limit plus radius is smaller than half the shortest side.

Populate the centers of the unit cells with independent five-component mixtures. Use the same twelve receptor channels and .035 noise as before. Interpolate the local mixture on all axes. The organism has no position, source bearing, source distance, motor calibration, contact identity beyond its own intake channels or reading from a remote site. Sensing precedes recognition. Motion, intake and observations remain separate from the controller.

## Paired worlds

Keep the same frozen encoder, regulator and 32-slot private memory from [the previous test](exploration-design.md). Use the current sensation as the matching key. Every link reflects the movement actually commanded. The observer can reconstruct position and intake from the starting geometry, movement table, recorded commands and disturbances.

Run the following controls in both spaces and with both movement laws.

- Use the learned regulator. Also replay its own override schedule to check exact recovery. Apply the schedule from the preceding individual in cyclic batch order, as before.
- Use fixed override probabilities 0, 1/32, 1/16, 1/8, 1/4, 1/2 and 1, with matched draws. An override still has some probability of selecting the preferred command.
- Independently translate the whole sensory field by a fresh uniform periodic offset before every reading. Keep the nutrient sources and actions fixed in world coordinates. Use the learned regulator. This intervention breaks the stable relationship between the field and physical location while preserving the distribution of readings for a uniformly sampled point. It can also change the regulator's choices. Repeat with uniform movement and require exact agreement of trajectories across the two sensory conditions.

Hold disturbance draws by moment and all starts fixed between controllers. Match the fields and starts between steady and disturbed motion. Movement noise affects both the experiences used to form a memory and the ability to retrace a route. A comparison across these conditions cannot separate those two effects alone.

## Measurements

The **primary contrast** is the difference in mean lower store over movements 385–768 between stable and translated sensing, using the trained regulator, on a disturbed plane. All other contrasts are exploratory. Report the effects of adaptive timing against the reassigned schedule and against the most successful fixed probability within each fit. Include uniform movement, the unmodified planner, proportion ever entering both sources, time with both stores above zero, and actual changes away from a maximizing command. Keep zeroes.

Use 96 worlds per body and fit with training seed plus 500,000 on the plane and plus 510,000 in the cube. Use blocks of 32 draws and measure 8 intervals of 96 movements. Use equal weights across worlds within each setting and across fits. Estimate pointwise 95% intervals with 32,768 paired whole-fit resamples and seed 717201. Show all eleven primary differences. No survival or evolutionary inference follows from these measures. A benefit from stable local readings can reflect the planner, the regulator or both.

## Exploratory check added during the transfer tests

After seeing that the first three follow-up fits on the disturbed plane all encountered both nutrients but rarely had two nonempty stores together, we added a [visit spacing analysis](../tools/inspect_visits.py). The [observer](../alife/analysis/recurrence.py) asks, after each nutrient receipt on movements 385 through 704 inclusive, how long until the body reaches that nutrient again and how long until it reaches the other one. Look strictly forward 4, 8, 15, 32 or 64 movements. A store last filled 15 movements ago still has one unit left. Measure waiting times capped at 64, counting all missed returns at the cap. All starts have 64 future decisions available. A receipt of both starts two observations. Neither receipt counts as a later one.

Also report the proportion of all individuals contributing at least one receipt during the starting window, and the fraction receiving both within it. The conditional measures weight receipts equally within a fit. This gives more influence to individuals that feed frequently. Average fits equally and exclude development as above, using bootstrap seed 717202. Compare the trained regulator, the unchanged planner and uniform movement. Include the earlier planes and volumes with distinct grid textures for context. Their geometry, signals, movements and contact rules differ from continuous motion. This comparison cannot isolate a single cause.
