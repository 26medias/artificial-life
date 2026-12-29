# Can selection change what an organism treats as familiar?

[Artificial Life](../README.md) · [Plan 24 in the research log](README.md#24--can-evolution-change-what-looks-familiar) · [Glossary of evolution](../GLOSSARY.md#evolution) · [Read the results](recognition.md)

> How close must two sightings be to count as the same thing? In these populations the matching rule can change at birth. Each child still has to build its own collection of experiences.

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

## Budget after a feasibility pilot

An excluded pilot with controller 108007 and environment seed 113011 used 32 populations of 16 for 640 ticks. With maintenance .07 and movement .03, all walkers persisted at zero replacement and all went extinct at full replacement. At maintenance .025 and movement .015, 12 populations persisted at full replacement. With maintenance .01 and free movement, 29 persisted. The average offset fell below the founder mean in stable environments. It also fell with replacement probability .1. There is little reason to assume a monotone trend across all rates.

Keep the extinction-prone world and the low-cost world. The latter gives descendants a greater chance to persist at full replacement. Use all seven remaining fixed-pool fits, in order 108011, 108029, 108047, 108061, 108079, 108089 and 108107. Pair them respectively with seven independent habitat seeds 113101, 113117, 113129, 113143, 113153, 113167 and 113179. Match random draws within each fit across interventions. Test 64 populations in each condition. The unit for intervals is one controller and its block of worlds. Use 32,768 paired bootstrap resamples with seed 113191.

- At each cost level, run 2D walkers at replacement fractions 0, .1, .25, .5 and 1. At both endpoints also carry the gene without expressing it, using the midpoint offset in every organism. Include the two endpoints with intermediate costs for comparison.
- Test transfer at low cost to rooted bodies and graph travelers at both endpoints. The 2D world has a 10 × 10 periodic field with stock limit one. The graph has 100 nodes and edges to nodes at offsets −4, −1, 1 and 4. A rooted opening involves no movement. The field restores .24 of the deficit at every location before consumption. Replacement after consumption never changes the mass left.
- Begin each population with 16 founders and room for 16 lives. Each starts with five energy units. Energy is capped at nine. An individual aged 12 ticks or more with at least seven units can bid for a birth. A successful parent transfers 3.5 units to the newborn. Resolve oversubscription by a random ordering of bidders. On the plane add an independent displacement with standard deviation 1.4 per axis to the parent's position. On a graph choose a random outgoing edge. Death occurs after 96 ticks or on exhaustion. Run 640 ticks.
- For both loci put founders at the 16 equally spaced interval midpoints between zero and 1.25 in independent random order. Inherit each with independent additive Gaussian mutation of standard deviation .05, clipped to the bounds. Private histories reset at birth. Track the number of living bodies, births, deaths, surviving generations, allele values and exact change due to each source at fixed intervals.

### Population and trait outcomes

Report the probability of persistence to tick 640, mean body count including empty habitats and time to extinction capped at 640. Never interpret the characteristic of the last occupants of an extinct world as a living population. For the trait measurement archive the most recent nonempty cohort of each population. Report its date, number of individuals and average offset. Also show mean offset over those worlds with living descendants at tick 640.

The main contrast is the difference in archived offset between full replacement and no replacement for low-cost walkers. Compare that difference with the same contrast on the unexpressed gene and on the marker. For each locus separate every step's change in population mean into three terms. For successful parents sum the deviations of their values from the previous mean. For deaths subtract their deviations. For mutation sum newborn values minus their parents' values. Divide each term by the new population size. Stop summing before an extinction step. Their sum must equal the difference between the last occupied and founder means. These describe accounting contributions and can include drift.

### A new life with an inherited offset

For low-cost walkers, sample eight individual genomes with replacement per archived cohort from each endpoint, using matched quantiles. Develop them in isolation with empty memory in fresh 96-tick worlds at both endpoint rates. Use fresh environment seeds obtained by adding 100,000 to each population seed. Give them the intermediate movement and maintenance costs to expose differences in survival. Disable reproduction, set the age limit above the test and retain every death. Measure time alive, net uptake and fraction of steps with intake. Also test a founder reference. Use the difference in mean life duration between the two origins in each target environment to assess whether the effect is specific to where the trait arose. The assay can include archived genes from extinct populations. It is a test of inherited differences under common conditions, separate from persistence or invasion in the original population.
