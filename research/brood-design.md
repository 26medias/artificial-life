# Can the capacity to learn arise in a reproducing population?

A [trained controller](hunger-design.md) can associate what a material looks like with its effect. That association belongs to the individual. In the [motor history study](motor-history-design.md) a second form of memory can change an individual's preferences from its own experience. We chose the next question after seeing the first three 192-step trials and earlier transfer measurements for a fourth controller. Can the strength and sign of this second kind of learning evolve from zero while individuals are born and die?

## What a newborn gets

Use the same trained network for every individual in a world. It contains the sensory encoder, associative memory mechanism, regulator, and motor readout. A child inherits two scalars. Both start at zero in every founder. At each birth add independent normal changes with standard deviation .15, then limit each value to [−1.5, 1.5]. The first number scales the private [motor update](motor-history-design.md). Zero disables the update and a negative value reverses its direction. The second is an unexpressed marker. The common starting population has no preference for repeating any command beyond that of the original network.

The child starts with an empty contact store, empty history, zero regulatory activity, zero baseline and zero private motor weights. No acquired value is copied. Neither the marker, identities, age, kinship, future outcomes, stock nor reproduction success are observations. In the unexpressed control both values can mutate but neither can change the controller. We can also hold all mutations at zero as an execution check.

## A life cycle with two reserves

Use the [spatial world](roaming-design.md) with a periodic square eight units across. Each material remains fixed and half of the six materials can wound. Every body samples spectra at four tips, remembers its last contact and senses both reserves. After opening a tip, draw up to five units. Divide a cell's stock proportionally if bodies compete. For each unit drawn on a harmful material take one unit of damage. Each step also consumes two energy and repairs one integrity. Each reserve is limited to 12. Restore 25% of missing food after intake. Use anchored and moving bodies. In a third setting move the food one cell along the first axis each step after regrowth and keep the bodies anchored.

Start 12 founders in 24 available slots, all with eight units of each reserve. Each has a uniformly sampled lifespan from 96 through 192 decisions. A body dies when it reaches the limit or when one or both reserves run out, whichever happens first. Resolve reserve depletion first for attributing deaths. Beginning at the twelfth decision a survivor with both reserves at or above a common threshold can request one offspring per step. Choose randomly among excess requests. A successful parent transfers five energy and five integrity to a child. A rejected request costs nothing. Place a newborn near its parent with independent normal displacement of standard deviation 1.5 along each axis, periodic wrapping and a new random orientation. The newborn starts acting at the next decision.

An individual that successfully reproduces will feel the drop in both reserves in its next reading. This may change what it learns about the preceding motor action. We supply no compensating reward or report of successful reproduction.

## First check that births can sustain the population

Before testing evolution, choose a birth threshold using separate pilot worlds. Keep the two genes at zero. Use training seeds 187101 and 187102 of the immediate and latent controllers, with 32 worlds per seed, mode and body. Use seeds 193001 and 193002 for fresh starts and draws respectively by training seed, matched across the two controllers, three settings and three thresholds. Keep all worlds for 512 decisions without replacing extinct populations. Record counts at 64, 128, 256 and 512.

Test thresholds 10, 8 and 6. Take the highest threshold at which each setting under the immediate controller retains at least half of its 64 worlds and median births per starting world reach 24. Use the midpoint of the central two counts. Report the latent results separately and use no genetic outcomes to pick a threshold. If none qualify, report the failure before adjusting the design. This pilot can establish that a world sustains reproduction. It cannot demonstrate selection for any trait.

## The first habitat failed this test

Among the 64 anchored populations with the immediate controller, the counts still occupied were **12, 11 and 2**, in threshold order. None reached 32. The mobile counts were 53, 54 and 54. With food moving under the tips all 64 survived at each threshold. We specified the following extension once those results were in, before testing other rates.

Keep the most demanding threshold of ten. Change only the fraction of missing stock that returns. Test .30, .35, .375, .40, .425, .45 and .50 in the anchored setting with the two immediate policies and the same calibration starts. Measure all seven. Select the **lowest** rate meeting the same occupancy and median birth criteria. At that rate check mobility and transport, then measure the three settings with the two latent controllers. Keep these calibration cases outside the evolution estimates.

Also keep .25 as an adverse environment. There may be few descendants, including none in some blocks. An extinct world supplies information about persistence even if it can supply no new individuals for a transfer test.
