# Can the same brain learn to feed without repeating sources?

[Artificial Life](../README.md) · [Plan 104 in the research log](README.md#104--what-if-theres-only-one-place-to-get-each-food) · [Glossary of learning](../GLOSSARY.md#learning) · [Read the results](homing.md)

> With repeating supplies a straight path might lead to another meal. With only one source of each food the animal may have to turn back. We keep the kind of brain and change where it gets to practice feeding.

In the [self-motion experiment](odometry-design.md), training took place on a surface that wraps around. A body could keep going away from the site of its last meal and reach a new copy of it. In the [supply test](tiles-design.md), nine of the eleven follow-up controllers on the plane had zero mean lower store late in the trial when only the nearest sources remained. A tenth retained very little. One retained almost half a store.

Here we change the training environment. Does a new policy with the same starting weights learn to keep both reserves filled when each nutrient comes from a single fixed place?

## Change only which contacts deliver intake

Give each newborn a disturbed plane with no walls. The original habitat generates a periodic chemical field, a starting point and two kinds of repeated source. For each nutrient, retain just the source nearest to the starting point. Do it once at birth. This chooses one pair of fixed locations in unbounded space. There is no reset. If the individual wanders away, it can go indefinitely without a meal. The chemical field still repeats. A matching local sensation can occur far away from any source.

Use the existing contact rule. Entering a source of radius .5 refills one store. Staying inside gives nothing more. Each movement consumes 1/16 of both capacities. The body can continue attempting to feed when a store is empty. This experiment does not include death. It can happen that a newborn starts inside a source and must leave before a first receipt.

Keep the local field sensor, noisy self-motion along fixed sensory axes, stores, intake pulses, randomly oriented and permuted commands, [private motor calibration and displacement records](../alife/neural/odometry.py), neural regulator and motor scorer. The network sees neither source coordinates nor any information about which physical copies were kept. It has no built-in instruction to search, alternate or return. The only task reward is .1 times the lower store after each movement.

## A matched change to training

Reuse the twelve starting points of the [earlier experiment](odometry-design.md#development-result-and-fixed-follow-up). Keep its repeated training fits as a comparison and train a second policy from each **original initialization** with fixed supplies. Keep the same frozen sensory model, batch seeds, disturbance streams, 600 batches of 192 individuals moving 192 times, optimizer and losses. From the first missed contact the two training histories can differ. The two networks have separate gradients.

This is an exploratory intervention on an existing set of starting points. We know the outcome of repeated training in other tests. Retain all starts. Use 227101 for development, record it before the other eleven new fits, and exclude it from estimates. If it fails, keep that failure. We will check the ordinary engine against accelerated execution and independently reconstruct intakes in unwrapped coordinates.

## Test on new ground

Draw 96 worlds per fit on each of the disturbed plane and disturbed volume, with seeds 640,000 and 650,000 above the training seed respectively. Use 768 movements in blocks of 32. Keep the same starting positions, sources, field, command wiring, noise and random draws at each step across conditions. Begin every life with empty movement records. Do no further fitting on tests or on volumes.

For both training methods, test the bodies with single supplies from birth and separately on fully repeated ground. For each learned policy include these conditions.

- Use all private records.
- Erase only the projections onto displacement since the last intake of each nutrient. Keep the lengths, preceding motion and learned command effects.
- Reverse the signs of both projections.
- Choose commands uniformly under the same motor draws.

Test that the ground changes no commands through the first missing intake, even at the contact itself. Uniform commands must agree across all environments and training methods. For each method the erase and reverse histories must agree with the original through one movement after the first receipt. No directional displacement exists earlier.

The primary comparison is the difference between training methods in mean lower store on moves 385–768 **on the plane with single supplies from birth and intact directions**. Subtract repeated training from fixed training. Include every individual, including those that never find anything. Separately measure how often individuals encounter both supplies at all, how often they receive both during the second half, and the fraction of late movements with two positive stores.

Report all starts. Estimate differences within each fit first. Give each of the eleven follow-up starts equal weight, and use 32,768 paired resamples of starts with seed 857201 for descriptive pointwise 95% intervals. Treat all other results as secondary. A difference would concern the training distribution. The fixed version changes source density, the consequences of going far away and the difficulty of a first discovery together. High intake alone does not establish navigation by remembered displacement. The interventions test whether those directional records matter.

## Development and follow-up

The [fixed-supply policy](../results/homing/policies/227101.json.gz) completed the 600 batches without changing the training procedure. Both methods started at 227101. The comparison policy had performed unusually well on repeating ground. Here is the [new test](../results/homing/evaluation/227101.json.gz) on the same 96 starting worlds per body and method. The lower store and the time with both positive use movements 385–768.

| Test ground | Training | Ever reached both | Reached both in second half | Lower store | Both positive |
|---|---|---:|---:|---:|---:|
| Fixed plane | Fixed | 78.12% | 78.12% | 50.44% | 76.77% |
| Fixed plane | Repeated | 14.58% | 14.58% | 9.07% | 14.25% |
| Fixed volume | Fixed | 42.71% | 42.71% | 26.37% | 36.52% |
| Fixed volume | Repeated | 0% | 0% | 0% | 0% |
| Repeated plane | Fixed | 100% | 100% | 66.06% | 98.97% |
| Repeated plane | Repeated | 100% | 100% | 62.63% | 97.03% |
| Repeated volume | Fixed | 100% | 100% | 63.80% | 92.24% |
| Repeated volume | Repeated | 100% | 100% | 52.00% | 75.85% |

On the fixed plane the primary difference was 41.37 points. Erasing only the displacement projections in the new policy reduced the lower store from 50.44% to .02% and the proportion ever reaching both supplies from 78.12% to 11.46%. Uniform movements found both in 28.12% of histories but retained only .02% in the lower store. Conditional results among those who found both could miss the largest effect of a policy.

Keep the entire plan unchanged. Use the remaining starts 227102–227112 and exclude every development result above. The small tests compared the same random input streams with and without fixed supplies. They also checked ordinary against captured training and evaluation. The development trajectories passed an independent CPU reconstruction.

[Training](../alife/experiments/homing.py) · [Evaluation](../alife/experiments/evaluate_homing.py) · [Physical validation](../alife/analysis/homing.py)
