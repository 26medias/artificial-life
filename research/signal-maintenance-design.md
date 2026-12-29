# Will individuals keep paying for useful communication?

[Artificial Life](../README.md) · [Plan 15 in the research log](README.md#15--who-keeps-paying-to-leave-a-scent) · [Glossary of evolution](../GLOSSARY.md#evolution) · [Read the results](signal-maintenance.md)

> Releasing a chemical trace costs the sender energy. A neighbor can benefit without paying. We let newborns inherit the ability to release a trace, then change how often neighbors are related.

The first fitted controller from the [physical signaling study](signaling-design.md) made a neighbor's resource choice highly accurate at a separation of one cell. In that fit both bodies paid to emit and both could save energy by disabling the emission actuator. The trained agents shared a reward. Here we keep the same weights and test whether an ability to release chemicals persists when each individual reproduces from its own account. [Floreano and colleagues](https://pubmed.ncbi.nlm.nih.gov/17320390/) studied relatedness and the level of selection in artificial communication. Their robots, mechanics and evolutionary procedure differ from this test.

Use all eight final shared-return fits trained at distance one and a price of .008, including any that fail. The first fit, 809, informed the design. The hypothesis is that the emission trait can lose ground under mixing and gain when descendants of the same individual grow together. Self-sensing, accidental costs, own effects of the partner's response or the absence of a convention can all complicate this prediction.

## What is inherited?

An asexual parent's descendants inherit its frozen weights and one binary trait. A value of one permits release. Zero disables the physical actuator even when the brain attempts release. Neither the actuator setting nor parent identity is reported by a receptor. Everyone has the same chemical receptors and intake actuators. Newborns start with empty recurrent state, empty regulatory state and a clean environment. There is no learning between generations and no mutation in this assay. Both variants start present. This tests persistence of an existing ability. The origin of the neural behavior requires another experiment.

## What counts as reproductive success?

Each generation starts with 512 individuals in 256 pairs. One member per pair experiences an initial contact, with independent random material and consequence. Both then have the opportunity to choose a site after six ticks. The common account starts at 3 per individual. Gains, injuries and secretion costs change **that individual's** resources. Include the involuntary exposure, which was excluded from the earlier training return. With the tested prices even the worst possible history ends above zero. Each individual's final account sets its probability of being a parent, normalized across the whole population. No extra term depends on group output, accurate communication or relatedness.

Fill each site pair for the next generation by sampling a first parent with replacement. With probability *r*, plant a second offspring of that parent nearby. Otherwise sample a second parent independently. The choices of which child receives the incidental exposure and the orientation within each pair are independent of genotype. Assigning the first sampled child to the exposed position has the same distribution by exchangeability. There is no kin recognition. Two independently sampled parents can still be the same individual.

Compare *r* = 0, .01, .10 and 1. Use the trained price .008, no price, a higher price .08 and blocked cross-transmission with price .008. Also assign equal reproductive weight to all individuals as a drift control under ordinary chemistry. Changing the price does not change a controller's inputs or decisions. Energy is available only to the parent lottery.

Use 128 populations, 384 generations, and exactly half carriers at the start in uniformly shuffled positions. Match demographic draws across treatments within each fit, and use the same draws across fits. Primary readouts are final carrier frequency and its change between *r* = 0 and .10 at the trained price. Include extinctions and fixations in the averages. Report the full trajectories and compare with the equal-parent control. Analyze variation across the eight fits. Populations share fitted policies and independent histories are drawn from a finite library. The population count is not a count of independently learned conventions.

## Verify the life distribution

Interactions reset completely each generation. For a fixed fit and two actuator settings, the joint lifetime outcomes are independent of everyone else. Use a library of 8,192 fresh matched worlds with both signs (seed 926813) for each combination of actuator settings, coupled or isolated. Sample a whole joint outcome per pair with replacement. Preserve the correlation between both bodies, the compulsory first contact and each individual's emission costs. Use fresh independent draws for each generation (seed 946331). Compare the lookup with direct execution on identical inputs and report individual returns separately by role. This is a finite approximation to repeating physical trials. Using this shortcut with moving neighbors, persistent fields or inherited private state would change the problem.

An independent calculation checks direction. Let *W(i, j)* be the expected personal final account of type *i* with type *j*, averaged equally over the two roles. At carrier fraction *p* among reproducing parents, the mean weights of the two types in the next generation are

- *w₁ = r W(1,1) + (1−r) [p W(1,1) + (1−p) W(1,0)]*.
- *w₀ = r W(0,0) + (1−r) [p W(0,1) + (1−p) W(0,0)]*.

The infinite-population update is *p w₁ / [p w₁ + (1−p) w₀]*. For the initial shuffle use independent pairing as the large-population approximation. Compare the expected advantage at .5 and the resulting trajectory with finite population outcomes. No individual is assigned a strategy value from this calculation. Report reversals and policies where disabling the actuator impairs the carrier's own use of experience.

## Replication of the parent lottery

The first fit's 128 equal-parent populations ended near .54 carriers with independent sampling, despite an expected .5. That deviation is similar in magnitude to the change we want to measure. The same lottery draws are used across fits. More fitted policies therefore cannot average away this part of the uncertainty.

Keep all eight interaction libraries fixed. With each controller run 8 more independent blocks of 128 populations over the same 384 generations. Use demographic seeds 947011, 947021, 947033, 947047, 947053, 947069, 947083 and 947101. Pair the draws across controllers and treatments within a block. Retain the paid, free and equal-parent conditions with independent sampling and with .1 probability of same-parent placement. Keep the trajectories in the initial experiment. In the replication save population counts every 64 generations and at the endpoint. Do not pool this replication with the first demographic seed.

Compare the final frequency at the trained price against free release and equal weights with independent parent draws. Also repeat the parent placement contrast at the trained price. Report the distribution across fitted policies and the variation across the 1,024 matched population indices after averaging the policies within each index. A percentile interval (32,768 resamples, seed 947151) over these indices describes demographic uncertainty conditional on the eight behavior libraries. It does not include uncertainty in learning or errors from approximating the continuous world draws by a finite library.
