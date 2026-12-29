# Can selection change what an individual finds reinforcing?

[Artificial Life](../README.md) · [Plan 87 in the research log](README.md#87--can-evolution-change-what-counts-as-a-reward) · [Glossary of learning](../GLOSSARY.md#learning) · [Read the results](valuation.md)

> A parent that has just provided for a child has less energy and health than a moment ago. If the parent learns from those losses, a successful birth might discourage the very action that made it possible. Could evolution change the lesson?

Paying for offspring can turn a good meal into an apparent loss of resources. A [controlled experiment with individual parents](fecundity-design.md) suggested that measuring the amount exported can increase the number of transfers. That experiment gave the measurement a positive weight by design. What sign, if any, will spread through a population if the body can measure the transfer and every weight starts at zero?

## One change to the architecture

Keep the [trained appetite controller](hunger-design.md), [private history of motor commands](motor-history-design.md), [births, deaths and two-reserve body](brood-design.md). There are four independently mutating inherited scalars. All founders have zeros. At each birth add a normal change with standard deviation .15 per scalar and clip to [−1.5, 1.5]. Every child starts with unmodified shared neural weights and empty private memory, regulation, motor weights and baseline.

The learner sees its own energy E, integrity I and the sum X of energy and integrity physically transferred out of those reserves at the last settlement. Each successful transfer costs five of each. A refused request and no request both produce zero. No individual senses newborn identity, its future, the birth count or the number of slots. In this world the only such outflow is a successful birth, so the measurement carries that information.

For fixed individual weights a, b and c, the change used for learning is

```text
M(t) = a E(t) + b I(t)
change(t) = M(t) − M(t−1) + c X(t)
```

Subtract the usual private running baseline before updating the preferences associated with the previous action. Keep the unadjusted M(t) as the next reference. The old ordinary learner has (1, 1, 0). Full compensation for a transfer requires c = (a + b) / 2. Thus positive c alone does not imply net positive reinforcement for transfer. The fourth scalar is an unexpressed marker. The underlying rule, choice of receptors and action basis remain designed. Only these inherited weights are subject to selection. The trained policy and associative store receive their usual readings in every condition. Only the private motor learner can use X.

## Paired populations

We wrote this plan after observing the earlier studies and before fitting a disjoint set of **16 new pairs** of immediate and latent controllers. Use the same training protocol and seeds 187117–187132. In numerical order pair each fit with seed 196101–196116 for the population histories. Pair all conditions within each fit. Use the earlier 64-world batches, 12 founders in 24 slots, .30 replenishment, threshold ten, 32-decision blocks and 2,048 continuous decisions. Include vacant worlds until the last census. Use the same checkpoints as the [learning coefficient study](brood-design.md).

Compare three conditions for each controller with anchored bodies, moving bodies, and anchored bodies on more plentiful ground (.50 replenishment). Every gene mutates in every condition.

- **Full** expresses a, b and c.
- **Reserves** expresses a and b. The outflow coefficient still mutates but cannot influence any action.
- **Silent** disables the entire private motor update. All other forms of individual memory and regulation remain available.

Check that a silent population never changes its private motor weights. Check physical balances, every accepted request, newborn resets, gene bounds, and the decomposition of mean shifts into births, deaths and transmission. Test exact behavioral equivalence at the two prescribed settings above and the absence of any other route from outflow to action.

## Measurements and decision rule

The **primary contrast** is the difference in the last living mean of c between full and reserves, in the anchored .30 setting with the immediate controller. A positive shift would support selection for an offset to the cost of reproduction. A negative shift would favor a larger apparent loss. An estimate near zero with substantial uncertainty would leave the sign unresolved. Use every starting world, including the final occupied state before an extinction. Also report the mean with empty worlds contributing zero and the proportion still occupied. Report the deviation c − (a + b) / 2 in full populations. Compare changes in the reserve terms, marker, births, time occupied and private weight changes. Analyze the other bodies, higher supply and regulation separately.

A shift with little demographic effect can reflect differences in competition within worlds. It cannot establish that transferring more improves a parent's lifetime or leaves fitter descendants. Gene linkage can move an unexpressed marker. Compare the marker in the same lineages and the shifts of each silent gene.

Use equal weights on worlds within a fit and on the 16 fresh fits. Use 32,768 paired resamples of whole fits, seed 196201, for descriptive pointwise 95% intervals and report signs by fit. Report all outcomes without removing runs based on persistence or the sign of any effect. The primary contrast is specified before any of these fits. Other comparisons are exploratory.
