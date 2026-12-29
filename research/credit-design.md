# Can neural regulation decide which action to reinforce?

[Artificial Life](../README.md) · [Plan 34 in the research log](README.md#34--which-lesson-should-a-creature-learn-from-a-good-meal) · [Glossary of learning](../GLOSSARY.md#learning) · [Read the results](credit.md)

> An animal moves and runs its pump, then gains energy. Which action deserves the credit? We give the animal enough capacity to adjust only one skill at a time and test how it makes that choice.

A [single early outcome](first-exchange.md) changed behavior hundreds of decisions later. Success while using a pump increased the chance of trying again. Losing energy with the pump idle increased it too. A common error signal can affect every recent action. Can a body learn to use the circumstances of an experience when deciding which of two policies to update?

## Change one link in the learner

Use the [shared field and six learners](exchange.md) with the same energetic costs and with ample reserves. Keep eight optical bearings, stock and scent at nine points each, and the same private actor and critic. Give each body one of eight motor mountings and one of two pump connections at birth. A reversed connection exchanges the two active commands. Idle is always idle. The connections remain private to the body mechanics. The regulator and action learner get no identifier, location, partner category, transfer amount, injury label or instruction about a useful strategy.

A second sensory pathway reads every bearing before attending. A seven-to-five encoder compresses each site's local stock, scent, presence, proximity, radial and lateral motion and touch. A decoder tries to reconstruct these channels during training. Queries use the two central samples, change in own energy, previous value prediction and two flags indicating use of the actuators at the preceding decision. All rays are eligible. Three recent frames of attended measurements and those six context values, plus four internal concentrations, drive a secretion network.

The **leaky** condition applies bounded uptake, cross-inhibition of the first two concentrations and decay. The **direct** condition replaces concentrations with the four current outputs. Both have recurrent feedback and the same fitted parameter count. The readout has two outputs. It cannot alter the sign of the reinforcement, the action basis, the value update or action probabilities directly.

The main experiment imposes a limit. At an update the network allocates a multiplier of three to **either** movement or pump learning. The other actor block gets zero reinforcement at this tick. This is a lottery with a learned probability. Both eligibility traces keep advancing. The shared norm limit on the whole private policy can still rescale both blocks. This is an imposed restriction on the new reinforcement signal, with no physical cost assigned to plasticity. A newborn has no previous action to reinforce.

A separate **unrestricted** leaky condition samples the two updates independently. It may enable either, both or neither with a multiplier of three for each enabled block. It tests whether selective updates have an advantage when the imposed restriction is removed.

## What was tried before this protocol?

Exploratory GPU runs used training seed 131003 and a small comparison at 131009. Continuous gains with full differentiation through 128 updates produced occasional large gradients and nearly constant gains. A 12-step derivative window and a 256-step first-order approximation both pushed rates near their upper limit. A fixed pair of 1 for movement and 3 for pump learning beat the first two pilots over 512 decisions. Sampling independent updates also gave near-universal updating. Imposing one update at a time produced more variation in the proposal. This observation motivated the present question. These runs are excluded from the comparisons.

## Training and independent units

Use the eight [training seeds](../alife/experiments/train_credit.py) starting at 131101 for each condition, pairing initial weights, worlds and action draws across conditions. Train on 480 successive batches, each with 192 new worlds and 128 decisions. Freeze the last shared parameters, including the encoder, attention and secretion network. Each test starts from empty private state.

Optimize the log probability of the sampled update with that body's own net energy as the return signal. Use generalized advantage estimates with discount .98, trace .93 and reward scale .05. Add a detached-input baseline loss weighted .25 and mean site reconstruction error weighted .025. Use Adam at .012 with global gradient norm capped at 1. The update lottery has a score gradient. No gradients pass through the physical world. Sharing parameters does not make the objective a sum of neighbors' returns. Other bodies learn simultaneously.

## Main comparisons

Use 512 held-out six-body worlds with seed 131251 as the evaluation batch key. Each run includes 512 decisions. Measure the first 128, the final 128 and all 512. Test all of the following with matching motor and pump draws.

1. Compare **leaky** against the best of eleven fixed lotteries allocating the update to movement with probability 0, .1, through 1. Use the best in hindsight for each horizon, fixed across all test bodies. The primary comparison uses mean net energy per body per tick in the first 128 decisions.
2. Check the value of timing. Replay the exact leaky choices of which block to update, then replay the same binary choices delayed by 32 steps, wrapping within each 128-step quarter. Leave the dummy choice at birth in place and rotate only the 127 real updates in the first quarter. Each individual receives exactly the same counts in each quarter. The primary timing comparison also uses the first 128. The full replay must reproduce the original decisions. This offline intervention uses information from later ticks and is a diagnostic control.
3. Compare against a deterministic division of the same total gain, using the same eleven fractions. Also test the original unit gains, fixed (1, 3), (3, 3), no actor updates, the trained unrestricted regulator and the direct network. A timing benefit inside a constrained learner need not beat these alternatives.

Report paired 95% descriptive percentile intervals from 32,768 resamples of the **eight training indices** with seed 131291, conditional on the evaluation worlds. Keep individual fits visible. Treat further comparisons as exploratory.

## What was learned?

- Test external sites and central readings removed only from the leaky regulator, uniform attention, removed reserve change, removed prediction, removed command flags and all six context values plus external measurements zeroed. The action basis and private reinforcement signal remain intact.
- Measure the proposed probability of pump reinforcement after the previous decision. Group by physical contact and whether the body tried either active pump command. Also examine contexts with successful withdrawals, voluntary outflow and loss. Only the observer knows these outcomes. Different rates alone cannot show that a cue is causal.
- Test whether a fixed-advantage comparison survives a change to the body. Use inertia .55 in all six bodies at test, with matched initial conditions. Compare both learned constrained models and fixed lotteries and splits.
- In a separate competition, use a focal leaky learner with five peers using the same fixed 50% lottery. Compare with changing only the focal body's rule to a fixed lottery. Report its net energy separately from group mean performance.

No survival or inheritance claim follows from these funded lives. A positive result could come from exploiting one of this habitat's regularities. Neither the architecture nor the measures give the concentrations an emotional meaning.
