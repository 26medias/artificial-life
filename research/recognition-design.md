# Can selection change what an organism treats as familiar?

The [encoder exchange](addressing-design.md) suggests a tradeoff. In the first two inspected fits, a fixed internal signal went with a memory that treated many new surfaces as familiar. In a stream of new materials that helped the body use evidence about the recent past. In a landscape with persistent resources, exchanging the memory's encoder for a more selective one improved survival. Here we ask whether individuals with a continuous inherited difference in sensory processing leave different numbers of descendants in different environments.

## One inherited difference

Use a fixed-pool controller. Preserve the trained encoder, decoder, intake policy, and all private update rules. Write *z(x)* for how the sensory encoder responds to a local reading *x*. When it looks up a memory and when it writes one, it uses the direction of

**z(x) − z(0) + g z(0)**.

The offspring inherits a scalar *g*. At one it has the original sensory address. At zero, an input producing only the baseline activation has zero address. A change in *g* can alter which memories are retrieved and overwritten. It cannot directly alter the input to the action policy, the physical reading, reaction to a first contact, storage cost or number of entries. There is no signal that distinguishes a previously visited location from a new one. Compare the effect with mapping everyone to the same *g* while still carrying and transmitting their genes.

Every founder also carries an independent neutral marker with identical range and mutation law. Newborns have empty private records. A founder's sensory associations and recent rewards do not pass to its offspring. The learned weights are shared within each population and do not change.

## A persistent habitat with local competition

Use overlapping generations in a shared resource landscape. The bodies draw from limited local stocks. Simultaneous requests for the same location split the available stock proportionally. Contacts and the associated movement use the [local four-tip body](foraging-design.md). Refusal costs maintenance but leaves the individual in place. Personal energy, age and space for newborns determine who can reproduce. A parent pays the energy it gives to a newborn only when placement succeeds. There is no artificial reward for classifying or remembering a surface.

Each location has a six-channel texture and one consequence. In one half of the world a new material has probability .85 of helping. In the other half the probability is .15. The boundary location is random. The two halves trade roles with probability .075 between ticks. Each location independently replaces its material with a specified probability after contacts. A replacement receives an independent new texture and a new consequence using the current probability. A retained material keeps its old consequence even when the regions trade roles. Replacing a material does not restore the local stock. No individual can observe any of these hidden variables.

The prediction is that persistent marks favor a lower offset than rapid replacement does. The prediction could fail. Organisms can move, gather in the richer half of a landscape or die before gathering evidence, and competition can make remembered stores less useful. We will measure extinction and neutral drift, test in new bodies with empty memories and move descendants between environments. Pilots will determine demographic feasibility and the final comparison budget.
