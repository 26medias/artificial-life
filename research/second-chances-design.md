# Why can a swimmer escape in a test and fail in a living pond?

[Inside the brain](../README.md#inside-pips-brain) · [How to read the test](../GLOSSARY.md) · [Training stages](swimming-design.md) · [Earlier chase](timing.md)

A swimmer keeps a warning, sees the biter coming and swims to safety. We put the same trained network into a pond where it has to feed, move and survive before the return. It gets bitten every time. What changed?

## A difference we noticed during another study

Network A (197017) escaped in all 256 isolated returns of the [training comparison](swimming-design.md) at the last stage. With no record of the injury it escaped in none. In the [earlier pond study](timing.md) it escaped in none of 254 eligible returns, even with access to the warning.

These comparisons use different ponds and different histories. Either could matter. In an exploratory check we took ponds 41101–41124 from the earlier study and ran the isolated return with the same number. In the 23 pairs with a stored bite, A escaped 23 times in isolation and zero after the full opening. We kept the animal in each setting but exchanged four numbers between them. The isolated swimmer then escaped only once. The pond swimmer escaped ten times. Exchanging just the contact records changed neither count. We looked at other parts of state including the body, visual history and current needs, and also at Pip. These were selected examples.

The four numbers are concentrations adjusted by a learned network. Some persist for longer than others. [Earlier work](after-hunger.md) showed that they can carry information about needs for a short time. We do not know what each represents. Finding that a change in concentrations is sufficient to change movement would still leave open how they came to differ.

## Compare the same starting points

This plan is written before testing new ponds 43001 through 43256. Use all eight fully trained buffered networks. Keep the discovery case A and development brain Pip separate. Use networks B to G (197029, 197037, 197049, 197061, 197071 and 197079) to ask how well the finding transfers.

For each network and pond number, run two histories.

- In the **pond**, let the swimmer live until the second approach as in the earlier chase. Require an actual earlier bite and a matching entry at the moment the second biter appears. Report exclusions. Use this same set of paired worlds for all comparisons.
- In **isolation**, run the controlled first bite of the training comparison. The pond number fixes the appearance of the biter in both tests. It can arrive from different directions. At release the isolated animal faces right at the center with no speed and 65% health and energy.

Duplicate each world at release. Change the incoming state once and let the body, brain and biter respond freely for up to 39 decisions. Every source of replacement values is the other history of the same network and pond. Never change the brain weights. Keep all untouched fields, including the biter, pose, current view and any other object, as they were in the receiving world.

1. Leave everything alone.
2. Copy only the four concentrations. The contact book and short histories stay where they were.
3. Copy only the contact book. Both books contain a record of the injury.
4. Copy just current energy and health.
5. Copy energy, health and concentrations together.
6. Copy one of the four concentrations at a time. Show all four outcomes. This is an exploratory check of which change can reproduce some of the effect, without presuming additivity.
7. Remove only the bite entry as a reference.

## What would be convincing?

For A the primary prediction is fewer escapes **in isolation after replacing the concentrations**. Count intact minus exchanged escapes as a percentage of eligible pairs. Report the four possible paired outcomes. Also compare the same exchange in the reverse direction. For both directions compare the contact book control, and count cases lost as well as cases gained. A high average can conceal different responses in different ponds.

For transfer, estimate the same primary difference for each of B through G and average them with equal weight. Show the spread over networks. For these six compute a descriptive 95% interval from 32,768 bootstrap samples of whole networks with replacement, NumPy default generator seed 363021. The new ponds remain fixed. Report Pip and A separately. All other comparisons are exploratory.

The swaps may produce combinations that never occur in an ordinary life. We can measure a causal effect of changing an initial signal under these conditions. We cannot assume that signal naturally encodes fear or that changing it removes every difference between histories.

## Follow-up planned after the first exchanges

Network A escaped all 255 eligible isolated returns. With concentrations from pond life it escaped 38 times, and with only concentration 4 replaced it escaped 41 times. Other networks are still being evaluated. In one further check with A, keeping the body still in pond 87 for more steps after the first bite was enough to turn an escape into a bite. The fourth concentration rose from 0.114 after eight decisions to 0.835 after 64. Pip and B showed a rise too, but still escaped there.

This suggests another explanation. The injury may have happened very recently, or we may simply be testing a brain whose slow signals are still changing after being initialized to zero. Give each animal four additional seconds of experience **before** the first bite. The warning will still be just as recent on return. Alternatively give the same extra time **after** the bite. Only the second case makes the warning older.

Run all eight final networks on 256 new isolated returns each (44001–44256). Use the same appearance, attacker placement and physical state for all three lengths of preparation. Keep the host clock, energy, health, current body, empty view outside the brief encounter and place fixed throughout preparation. Only the controller gets extra decisions. Its regulator continues to read the body and update the concentrations. Include every world.

- Ordinary. One encounter view then seven empty views, the first with injury feedback.
- Wait before. Add 48 empty decisions before the ordinary sequence.
- Wait after. Add 48 empty decisions after the ordinary sequence.

Verify that the approaching biter, body, contact entry, previous images and three frames of regulator input match across preparations. The concentrations may differ. For the two longer preparations, also replace the fourth concentration alone with its value from the short history at the start of the return. Leave the other concentrations as they are. Measure escape and the first push away from the biter.

The main prediction for A is that simply waiting **before** the first encounter reduces escapes compared with the ordinary preparation. Compare the two long preparations and report the effect of restoring the fourth concentration for both. Keep these tests separate from the original exchanges. Include all other brains as descriptive checks. A difference after waiting before the injury cannot be explained by the age of this memory alone. The design does not establish a biological meaning for a concentration, or show that learning to keep time was useful in training.
