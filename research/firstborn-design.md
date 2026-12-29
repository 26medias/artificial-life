# Would a warning help if we let the family grow on its own?

[The earlier two-swimmer test](two-swimmers.md) · [A different experiment with newborns](warnings.md) · [How the pond works](../POND.md) · [Glossary](../GLOSSARY.md)

We previously put a second swimmer in the path of a biter. Changing where we put it sometimes reversed the effect of a warning. What happens if we leave the pond alone, wait for the first baby, then copy a parent’s bite memory into its child?

In the opening pond, 87, we watched six minutes of ordinary life. The first **grandchild** hatched while a biter was charging. The baby was bitten 18 strokes later. We tried copying the parent’s bite memory, fruit memory or both at birth. Only the two copies with the warning escaped. We found this one example while exploring. We want to know what happens when we pick a birth before knowing who is in danger.

## Which families count?

Start one ordinary swimmer per pond. Use the eight [trained networks](swimming.md) in ponds 47001 through 47256, 256 fresh starts per network. Keep the development network, Pip’s, separate from the other seven. Keep food, attacks, metabolism, inheritance and births running as usual. Leave memory on and make no player moves.

Stop at the first birth, the founder’s death or 120 seconds, whichever happens first. A family qualifies if there is a first birth by then and the parent has a contact record matching the biter’s surface and the injury it caused. Count deaths before birth, timeouts and births without that record separately. Never select another baby to replace one that does not qualify.

## What do we change?

1. Copy the entire pond at the end of the stroke when the baby hatches. Both animals keep their own bodies. The parent keeps its private experience.
2. Let the baby start with empty memory in one pond. In the other give it only a copy of the parent’s bite entry. The host supplies the warning. Neither animal chooses to send it.
3. Follow the attack already under way or, if none is active, the next attack. Stop when the biter bites or gives up. Allow up to 33 seconds after birth. A new attack starts every 29 seconds at this age of the pond and lasts at most 3¼ seconds. With a 60-second wait between births and a minimum age of 36 seconds for having young, no third swimmer can join during this test.
4. Record the outcome in both ponds, including which animal was bitten, who was alive at the end and whether an attack was already under way at birth. If the target dies before a miss can be recorded, check for actual contact. If both animals die before an attack, count both as lost. Flag any unresolved attack or timeout with survivors. Inspect such cases before interpreting the result.

## How do we score a warning?

**Prediction.** The firstborn is more likely to finish the encounter alive and unbitten when given the warning. A baby that starves before the chase ends fails this test. Compute the change in that fraction in percentage points for each network, then average the changes over the seven other networks with equal weight. Report any network with no qualifying family separately. For a descriptive 95% interval, resample the contributing networks 32,768 times with replacement, holding their ponds fixed, with NumPy default generator seed 366011.

Also show the results for the parent and for both animals together, how often a bite changes recipient, and how often a baby is helped or hurt in the same pond. Show the development network separately. Compare births during attacks to births between attacks as an exploratory check. Repeat the simulations and compare the individual results.

This tests short-term effects in families that managed an early birth after contact with a biter. A difference could come from competing for a meal, changing what the other swimmer sees or getting in the way of the biter. It cannot tell us whether warning behavior could evolve.
