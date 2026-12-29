# When should a body forget what it learned?

[Artificial Life](../README.md) · [Plan 47 in the research log](README.md#47--when-should-an-animal-let-go-of-a-memory) · [Glossary of brains and memory](../GLOSSARY.md#brains-and-memory) · [Read the results](revision.md)

> A memory of safe food is useful until the same food starts hurting you. In this first test we supply the order of encounters, so a creature’s earlier decisions cannot change what evidence it gets to see.

A body in [study 45](evidence.md) could learn that appearance predicted injury. If the same materials suddenly become safe, it still makes sense to pay attention to appearance. If speed becomes the better guide, the body may also need to change how it compares experiences. Can a learned regulator control how long these two kinds of knowledge persist?

## What the body can change

Freeze each of the eight adaptive sensory projections from study 45. The body predicts a gain or injury from a noisy reading. It can then sense the contact and the outcome. Each of its four heads scores that outcome using only older records. The body enters the new record at full strength. It can multiply the strengths of **all older records** by a common fraction and multiply **all accumulated log scores**, including the current contribution, by another. A zero for the latter restores equal confidence. No record can survive more than eight further writes. The regulator cannot pick which head to trust, which material to forget or what outcome to store.

For the current contact and the previous two, supply tactile embeddings, pre-write forecasts and support, each head's prior share and log score for this outcome, the experienced outcome and the absolute error of the combined tactile forecast. The attention weights here are private estimates. Neither a cue identity nor information about a change is available. A neural regulator reads those frames and the previous concentrations. A 24-unit hidden layer drives four bounded signals. Use a linear readout and two sigmoids to control retention. The clock counts contacts. Compare three fits starting with matched parameters.

- **Leaky** uses the [standard reservoirs](../alife/neural/regulation.py) with separate accumulation, decay and mutual inhibition of the first pair.
- **Tied** uses the same dynamics and applies the mean of the two logits to both outputs.
- **Direct** replaces each concentration with its drive at every contact. It still has access to the previous four values and the three frames.

Two pilots used the excluded projection seed 153001, regulator seed 155003 and 768 test lives from seed 155007. With a signed error, no individual log score inputs and 200 updates, one regulator produced almost constant retentions. Adding the head scores, using absolute error, reducing the learning rate and training for 475 updates produced sharp drops in both retentions after a reversal. Both pilots informed the design. Neither contributes to the estimates.

## Fit and controls

Use the [original contact generator](evidence-design.md) with 24 events. Each life starts with either appearance or motion determining the consequences, with equal probability. Randomly keep the mapping, reverse all its signs or switch to the other cue with its own independent assignment, each with probability one third. Draw the number of contacts before this boundary uniformly from 6 through 18. Use 800 CPU Adam updates of 128 fresh lives per fit, learning rate .009 for 500 updates then .003, clipping gradient norm at one. Minimize mean negative log probability of the outcome over contacts 2–24. Use the eight projection seeds plus 2,000 for training. Keep the final weights.

Include three controls using each frozen projection.

1. Keep both fractions at one, reproducing the memory of study 45.
2. Choose two constant fractions independently from 0, .25, .50, .625, .75, .875 and 1.
3. Use a programmed surprise response. When the tactile forecast gives the experienced outcome less than .1, .2, .3 or .4 probability, clear older records and keep either 0, .5 or 1 of the scores. Otherwise retain everything.

For the last two controls choose the best setting separately for each projection by the test objective below on a common calibration sample of 1,024 lives per condition with seed 155101. Resolve ties by listing order, record retention or threshold first. The calibration and test lives have the same timing. This gives the simple rules access to the evaluation distribution.

## Test in paired lives

Use 2,048 lives with seed 155137. Replay identical physical measurements across the six combinations of starting cue and change. The boundary always follows twelve contacts. Compare forecasts **before** the touch and outcome at each event. The primary score is average log loss over events 13–24, equally weighted across the six conditions. Lower values are better. Compare leaky regulation to each control and to the tied and direct fits. Report each starting cue and change separately, including the cost when nothing changes. Inspect the time courses of predicted probability, loss and the two retention fractions. The first changed event counts even though the learner cannot yet have evidence of change.

For the leaky model, save the fractions from each life with no change. After a reversal or switch, replay these fractions on their physical twin for records alone, scores alone or both. The body still receives its actual outcomes. Any unconstrained channel can respond to the intervention. Compare each with normal adaptation. This tests how much the retentions chosen in response to new experience matter. It cannot establish that the regulator identifies the type of change.

Average within a fit before computing differences. Use 32,768 paired bootstrap resamples over the eight training indices with seed 155151 for descriptive 95% intervals. Archive trial means by event, all calibration scores, fitted parameters and per-fit differences. Each life here receives an exogenous stream of contacts. Transfer to a body choosing its own actions is a separate question.
