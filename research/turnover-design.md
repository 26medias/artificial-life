# Can a population evolve a way of moving through its own births and deaths?

A [group search](pressures-design.md) can test each steering network in a group where everyone uses it. In the [mixed population](mixed-travel-design.md) each individual pays for offspring, but whole steering networks have already undergone group selection. We want to start each small body with **independent random synapses** instead. Can lineages persist and acquire a shared way of traveling without anyone ranking controllers?

## Find a viable starting environment

At the original cost of .045 per tick, most random bodies in earlier short trials died before they could raise a family. In the first seven group searches, unselected controllers averaged about .031 units of food per post-movement tick alive, including the last meal. Those trials used a single controller for every body and had no births. They do not establish the viability of a heterogeneous population.

Use the [short-range hunter and life cycle](mixed-travel-design.md) with lethal contact. Test costs .045, .036, .030, .024, .018 and .012 per decision. Use the first hunter, 64 independent worlds at each cost, the same physical starts, initial synapses and random streams across costs, seed 183001. Follow all worlds for 2,048 decisions including empty worlds. Show occupancy and births through time. Pick the **highest** cost at which at least half of worlds are occupied at the end and median cumulative births across all starting worlds reach 56, four times the initial number of individuals. Use the midpoint of the two central observations in calculating the median. If none meet both conditions, report that outcome before revising the habitat. Do not use movement, relatedness or gene measurements to pick a cost. Keep this calibration separate from later tests.

## Allow real lineages

Fourteen small founders have capacity for 24 living individuals in a periodic square. Each has 24 directional optical measurements and 24 local measurements of stock and access. The reflection-symmetric steering network sums votes across bearings. Its architecture, speed, turning limit, metabolic budget, reproduction rules and receptors are designed. The pursuing body uses a neural policy fitted previously. No controller gets a family label, survival score, target position, neighbor list or group statistics.

Each small founder starts with 50 independent normal weights of standard deviation .55 centered on zero. When a birth succeeds the parent's reserves pay the entire endowment of 1.28. A child receives its parent's steering weights. Each value independently has probability 1/50 of an additive normal perturbation with standard deviation .18. Limit initial and inherited values to ±4. Newborns start near the parent with an independent heading and life span. There are no outside immigrants, replacements for lost worlds, fitness weights, individual learning or group selection. Other bodies are moving, competing, feeding and dying throughout each birth.

The calibration tests whether enough births can occur for an inheritance experiment. It cannot establish evolution of coordinated travel. Specify comparisons of inheritance, movement and persistence separately before those tests.
