# Can an inherited circuit change what an organism learns from the same outcome?

[Artificial Life](../README.md) · [Plan 92 in the research log](README.md#92--can-internal-signals-change-the-lesson-learned-from-a-meal) · [Glossary of brains and memory](../GLOSSARY.md#brains-and-memory) · [Read the results](revaluation.md)

> Imagine that a small meal after a long hungry spell teaches a stronger lesson than the same meal when full. Here inherited connections let changes in an animal’s internal signals alter how strongly it learns from the consequences of a movement.

The first eight controller pairs in the [valuation study](valuation-design.md) often placed a negative weight on integrity under slow food renewal and a positive weight on richer ground. This observation across populations motivated a question about individuals. Can selection link internal regulation to learning, so that a given physical change reinforces an action differently at different moments in one life?

Keep the 16 pairs of fitted immediate and latent controllers from that study. The encoder for local measurements, associative store, gland and policy keep the same learned functions. Each body adapts its own motor preferences. Only the coefficients of reinforcement evolve. We specified this test before starting the new populations.

## Timing

Let q be the two concentrations produced by the regulator at a decision. The gland sees recent sensory embeddings and body signals. It has no season input. Its outputs already help choose the action. Let three inherited weights form a vector w. Six new loci form a matrix A with three rows and two columns. A silent marker also mutates. All loci start at zero, receive independent Gaussian noise with standard deviation .15 at birth and stay in [−1.5, 1.5].

When the body acts at t, its regulatory change is q(t) − q(t−1). When it receives the outcome at t + 1, compute

```text
weights = clip(w + A [q(t) − q(t−1)], −1.5, 1.5)
change  = weights · [Δenergy, Δintegrity, outflow]
```

The same weights price both ends of each physical change. Changing a weight alone earns nothing. Outflow counts the energy and integrity paid out to a child once. Use the [running baseline and motor update](motor-history-design.md). No reinforcement occurs before the first action. The initial concentrations are zero. Private history, earlier measurements, concentrations, motor preferences and associative records reset at birth.

The matrix has no direct route to motor commands. Zeroing it must recover the fixed measurement. Neither signal has an assigned emotional meaning here. A detected use would not establish subjective experience.

## Population phase

Use the [same paid births and physical rules](brood-design.md), four local tips, anchored bodies, 12 founders, 24 slots, 64 worlds per fit and 2,048 steps. Restore a fraction of the missing food after consumption. Compare a constant fraction of .40 to alternating .30 and .50 every 16 decisions. Start each world at an independent uniform phase in the 32-step cycle. Equal average fractions need not yield equal amounts of food.

In each condition, let one population express the matrix. In its paired control the six matrix genes mutate and pass to descendants but have no effect on reinforcement. The three fixed weights operate in both. Use population seeds 203101–203116 in fit order with 32-step draw blocks on CUDA. Verify the two reserve balances, food stock, births, private resets and changes in each inherited coefficient due to births, deaths and transmission. Preserve the final genes and each world’s last occupied mean, including worlds that go extinct.

## Competition phase

Draw two living donors uniformly with replacement from each occupied final population using CPU seeds 204101–204116. For each donor start a new contest with six founders carrying the inherited combination and six carrying the same genes with only the matrix set to zero. Allow expression of the matrix even when the source population kept it silent. This measures what variation untested by selection can do. Begin with no parental experience, stop mutation and keep the same renewal regime in fresh worlds.

Use both assignments of the starting positions with seeds 205101–205116 on CUDA, following the [reciprocal competition procedure](lineage-test-design.md). At 512 decisions count living bodies with the matrix minus living bodies with it removed. Average over the two assignments, the two donors and the eligible worlds within each fit. Include double extinctions in new competitions with a difference of zero. Report donor coverage. A fit without any surviving source has an undefined transfer contrast.

## Inference

The **primary test** uses the latent controller on alternating ground. Subtract the competition margin of matrices from silent populations from that of matrices expressed during evolution. A positive difference means that the evolved combination competes better relative to its own fixed component than the silent comparison does. Report each margin separately. Both could be negative even when their difference is positive.

Compare immediate regulation and constant renewal separately. Examine whether the advantage changes with renewal, how often the source populations persist, how many births occur and how strongly the matrix changes reinforcement on experienced transitions. These are secondary outcomes. Both source populations also evolve the fixed weights. Changes of genetic background and selection against harmful variants could contribute to an apparent advantage.

Show every paired effect. Use equally weighted means over the 16 controller pairs and descriptive pointwise 95% intervals from 32,768 resamples of whole pairs, seed 203201. Do not count donors, lineages, positions or offspring as independent fits. Keep undefined estimates visible.

## Running the study

The [implementation](../alife/experiments/revaluation.py) uses the [earlier fits](valuation-design.md). The default output directory is `runs/revaluation`. Each compressed file contains the population history, eligible donor worlds, the sampled coefficients and both position assignments of all the contests. The summary uses `ticks` for the population phase and `test_ticks` for the contests.

```bash
python -m alife.experiments.revaluation --device cuda --capture 4 --resume
python -m alife.experiments.revaluation --audit
python -m alife.experiments.revaluation --device cuda --capture 4 --reproduce
```

The [tests](../tests/test_revaluation.py) use small worlds and generated weights. They cover the case of no surviving donors, the effect of swapping two identical families, exact recovery of the fixed learner, and a change in renewal phase with unchanged sensory readings.

For each fit, `magnitude` is the mean absolute difference in feedback with the matrix active versus set to zero on the same observed transition. `changed` is the fraction of updates with an absolute difference greater than 0.000001. Pool transitions within a fit, excluding first decisions. A body that dies receives no later update. These quantities describe what the circuit did on the experienced history. The separate competitions allow histories to diverge.
