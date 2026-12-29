# Do the previous sensations matter for assigning credit?

[Artificial Life](../README.md) · [Plan 35 in the research log](README.md#35--does-a-sensation-matter-after-it-leaves-short-term-memory) · [Glossary of brains and memory](../GLOSSARY.md#brains-and-memory) · [Read the results](credit-memory.md)

> A creature can learn from a gain of energy by adjusting how it moves or how it pumps. Here a fleeting sensation can influence that decision through a longer-lasting internal signal, even when the sensation itself is gone.

The [learning rate study](credit-design.md) tests how organisms assign a reinforcement update to one of two simultaneous commands. The first two leaky fits suggested that updates go to the pump more often after physical contact. This relationship could result from a response to touch alone. It could also arise from context carried over from previous decisions. Use fresh worlds, retain all eight fits, and keep these follow-up tests separate from the original predictions.

## Change a reading on a recorded life

In 128 worlds of six bodies, record the first 128 decisions of the leaky and direct regulators. Use the original course with a new seed key of 133001. Record the actual site and central readings, internal context, proposed probabilities, concentrations and choices. Use these lives for the following two measurements and to fit small lookup tables. Keep all traces private during simulation.

**Which measurements can change a proposal?** At a single tick replace readings with those from the same slot in the next independent world, wrapping at the end of the batch. Both bodies have the same age. Leave the history and previous concentrations alone. Measure the mean absolute change in the probability of reinforcing the pump. Repeat for stock, scent, surface presence and proximity together, relative motion, touch, reserve change, prediction and the two preceding command flags. Check a joint replacement of all inputs. Use every origin after the first decision that has at least 16 more decisions available. Compare the same input replacement at each origin separately. Such transfers can produce inconsistent combinations of readings. They measure sensitivity rather than the prevalence of those combinations.

**How long does the change last?** Replace a single attended frame, then replay the original subsequent frames through the regulator. Use the same replacement across lags. The network receives three recent frames and the current internal concentrations. Test the probability difference at lags 0, 1, 2, 3, 4, 8 and 16. At lag 3 the replaced frame has left the input history. Any remaining effect travels through the recurrent signal dynamics. Compare leaky and direct. Restore the original concentrations before lag 3 as a control. Verify that replaying the original inputs reproduces the proposals.

This intervention isolates one module. We deliberately hold subsequent observations, private action weights and movement history fixed. A change in the proposed probability does not by itself demonstrate a benefit in the physical world.

## Replace the regulator in free lives

Keep the original private learning rule, movement, hidden connections, categorical choice of which actuator to update, energy returns and action draws. Try the following transparent alternatives.

- **Touch** reinforces the pump if any ray currently reports touch and reinforces movement otherwise.
- **Touch and use** also requires that the pump was active in the preceding decision.
- **Table** records the leaky regulator's average probability for each of eight combinations of current touch, preceding pump use and positive reserve change. Use the overall mean for any empty bin.
- **Majority** uses the same fitted table but always chooses the more probable update. Resolve a tie in favor of movement.

These are designed comparisons and imitations. The original regulator saw no such rule or supervision. No alternative sees the contact ledger, true pump connection, other bodies' weights or an identity label. The direct regulator also runs in these worlds for comparison.

Test the first 128 and all 256 decisions of 256 new worlds, seed key 133019, at inertia 0 and .55. Use six copies of the tested rule in each world. The primary comparison is the change in mean net energy per tick due to replacing leaky regulation with the table in the first 128 decisions at inertia zero. Compare the table's predictions with the network's own held-out proposals along the network's undisturbed trajectories as well. Similar choices on those trajectories need not prevent divergence in free movement.

Use the eight training indices as paired units with 32,768 descriptive bootstrap resamples, seed 133031. The temporal and channel measurements are exploratory. No hypothesis requires a complex regulatory pathway to outperform a simple approximation.
