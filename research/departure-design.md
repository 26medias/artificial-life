# Can a body detect the need to try another action before it tries one?

[Artificial Life](../README.md) · [Plan 69 in the research log](README.md#69--how-would-you-know-its-time-to-try-something-new) · [Glossary of learning](../GLOSSARY.md#learning) · [Read the results](departure.md)

> Imagine your usual meal gets smaller. That gives you a reason to try something else. Now imagine the food you never eat has improved. Could your usual meal tell you that? Here we watch how long it takes an animal to try the alternative.

In the [transfer test](transfer-choice.md), a trained rule often kept choosing the same steering motor after another motor became more useful. Giving the body a trial and changing its report changed the next choice. Here we ask whether the body's old routine provides any evidence that conditions changed. This design uses the earlier results to choose the comparisons.

## Estimate first departure without waiting for a rare event

Choose a reference option before observing future actions. At a checkpoint, make one copy where the world stays the same and one where it changes. Use the same future physical disturbances. In both copies force the reference option for all future decisions. The underlying motor still receives its actual senses and the selector updates from its own feedback, including the option it executed.

Let `q[t]` be the probability that the original selector would have chosen the reference option at decision `t` along this path. Conditional on this checkpoint and on the physical disturbances, the chance of staying through decision `n` is the product of `q[1]` through `q[n]`. All histories that stay follow exactly this path. No assumption of a constant rate is needed. We average products across worlds. Taking the product of average rates would erase persistent individual differences.

The probability of having departed by decision `n` is one minus that product. Use the interval widths of the controller's inverse cumulative sampling rule, with the last option receiving any rounding remainder. This estimates probabilities for independent continuous uniform draws. Also replay the *actual* draws to predict which bodies depart, and when. Compare with a free copy through 12 decisions. The two must agree in probabilities and physical outcomes before the first departure and in probabilities and first departure time at that decision. Later choices on the free branch are outside this diagnostic.

## Three changes, the same frozen selector

For each of the eight pool networks from the [transfer test](transfer-choice-design.md), use 256 fresh starts per condition on CPU. Keep the first fit separate. Index the seeds in fit order, starting at 178601 for the stationary body and 178701 for both mobile histories. Use a [prepared draw table](../alife/learning/windows.py) with 20 past and 60 future decisions. Every selector runs freely during the past. No controller sees a world label, switch, reference option, clock, alternate outcome or future draw.

| Past | Reference option after the checkpoint | Changed future | Unchanged future |
|---|---|---|---|
| Three inlet filters with stable metabolism | Filter matched to the initially usable band | Metabolize the next band in cyclic order | Keep using the original band |
| Scraping exposes food | Rough-trained steering network | Scraping stops | Scraping continues |
| Scraping has no effect | Smooth-trained steering network | Scraping starts | Disk stays smooth |

In the stationary case all other settings match the original training flows except that spontaneous switches are disabled. An inlet choice lasts one tick. In the mobile cases use the paired steering networks from the previous test. An option lasts 32 ticks. Feedback is mean intake per tick divided by .03. Changes affect only a hidden property of intake or the disk. Do not reset the body, previous option, pending credit, stock or private memory.

The candidate reference is specified externally, even for bodies which happened to choose differently on their last past decision. The endpoint means **at least one use of any other option after the checkpoint**. The program imposes no instruction to persist on the free branch.

## Measurements and alternatives

The primary contrast is the change in probability of departure by decision 12, changed minus unchanged, for the pool selector **when scraping starts**. Compare that contrast with the other two cases. Show the curves across 60 decisions and every starting fit. Count the fraction of lives with any difference in the selector's intake readings, and in its probabilities, up to the relevant choice. The last meal at the checkpoint precedes the change, so the first choice must agree. Also report mean absolute differences to detect cancellation.

Replay the same actual past choices and reports and the same future reference path through three alternatives. These are off-policy tests of a decision rule given identical evidence. They do not estimate how these selectors would have moved in their own pasts.

1. Use the paired direct network that reads three frames without accumulating concentrations.
2. Use the pool network with all intake readings halved throughout, including the past.
3. Use the original pool network and halve only feedback from meals collected **after** the checkpoint. The first decision consumes the original final past meal.

The comparisons separate evidence a motor supplies from effects of earlier experience and scale. For each summary, average within each fit and then across seven follow-up fits. Use descriptive pointwise intervals from 32,768 whole-fit bootstrap draws, seed 178801. The imposed paths alone cannot establish an intake or survival advantage for exploration.
