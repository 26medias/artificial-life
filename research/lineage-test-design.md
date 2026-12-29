# Does an inherited way of valuing an experience help a lineage compete?

[Artificial Life](../README.md) · [Plan 91 in the research log](README.md#91--can-a-family-benefit-from-the-way-its-ancestors-valued-a-meal) · [Glossary of evolution](../GLOSSARY.md#evolution) · [Read the results](lineage-test.md)

> Two families share the same food. They can differ in how the cost of feeding a child affects what the parent learns. A trait that spread in the past gets a fresh test against a rival on the same ground.

In the first six paired runs of the [valuation study](valuation-design.md) we saw changes in more than one inherited coefficient. Some surviving populations had a negative mean coefficient on integrity. Several placed positive weight on outflow to offspring. These observations motivated this test. A gene can spread because of another trait carried by the same families. Can we find a benefit when competitors differ in just one part of how they learn?

## Rebuild two lineages from the same individual

Use each of the 16 pairs of fitted controllers, sampled from the anchored, .30 replenishment, fully expressed population after 2,048 decisions. Within every occupied source world draw two living organisms uniformly with replacement. A draw defines a separate competition. A source world with no survivors has no transferable genome. Report this coverage. Preserve the actual four inherited values of each donor, including the silent marker. Leave all acquired records, individual motor weights, gland state and physiology behind.

Give six of twelve new founders the measured combination and six a variant. All start on fresh ground with empty private state and equal reserves. Add a lineage label which the learning system never reads. No further mutation occurs. The shared neural policy is fixed. Let newborns compete in the same space as their parents. Each successful parent pays five energy and five integrity. Keep the [physical rules](brood-design.md), including the capacity of 24 bodies.

Run a second world with the exact same positions, environmental draws and action draws by slot. Reverse which six starting positions receive the original combination. Both copies are needed because a location or draw can favor a family by chance. Once births and deaths diverge the same random numbers may reach different individuals.

## Vary the private measurement

Let a, b and c be the inherited weights on energy, integrity and outflow in the private learning signal. With equal payments from both stores, a transfer of X in total contributes `[c − (a + b) / 2] X`. Changes affect reinforcement only. Both the physical injury and the reserve readings available to the shared policy stay intact.

| Competitor | What changes from the donor |
|---|---|
| No outflow | Set c to zero. The learner still experiences both reserve debits. |
| No integrity | Set b to zero and leave c alone. This changes sensitivity to injury, repair and the transfer. |
| No integrity, matched payment | Set b to zero and replace c by c − b / 2. This preserves the algebraic effect of the payment. The adjusted coefficient can exceed the bounds used during evolution. |
| No energy | Set a to zero. The controller still senses energy. |
| No private update | Set all three weights to zero. Other memory and regulation remain active. |
| Identical | Copy all weights. Exchanging the labels must give exact opposite counts and a zero paired difference at every census. |

All other inherited values stay with the donor. Verify new memories and inherited values after births. Account separately for each lineage’s births, deaths, number alive, decisions, intake and damage. Never classify a lineage by its success.

## Test and limits

The **primary comparison** uses the immediate controller in the original anchored environment. At 512 decisions subtract the number of living descendants with c set to zero from the number with the donor coefficients. The founding bodies have a maximum lifespan of 192. Average across the two starting assignments, both sampled donors, eligible source worlds and finally the 16 independently fitted controllers. Keep extinctions in the new worlds with both counts zero. Report the lineage counts, loss of one or both lineages and birth and death differences at 64, 128, 256 and 512 steps. Also show the effect for each fit. Separate the first six fits that motivated this follow-up from the remaining ten in a sensitivity check.

Repeat with a moving body on the same supply rate and with the latent controller. These comparisons and all other variants are exploratory. The moving test transfers the very same donors from anchored populations. It does not sample an independently evolved mobile population.

Use CPU donor draws keyed by 201101 through 201116 in fit order. Use seed 202101 through 202116 for the CUDA ground and decision streams, 32-decision blocks and 32,768 paired resamples of whole fits with seed 201201 for descriptive pointwise 95% intervals. Mark the estimate undefined if a fit has no occupied source world. Do not drop the fit.

This is a competition between two equally common founder types. A lineage can do well in that setting and still fail when rare. Sampling surviving genomes conditions on the outcome of evolution. The study cannot establish that every proposed mutation would have been beneficial to its ancestor, or that a negative integrity weight makes injury desirable.

## Additional ground sample

The first implementation check used fit 187117 on CPU, then CUDA with seed 202101. Both identical competitions gave an exact zero. For the outflow change the CPU difference was +1.22 bodies and the CUDA difference was −0.75. The same integer seed on these backends produces different ground, positions and future draws. A second backend is useful as a separate sample. It is not a controlled test of numerical precision.

Keep the CUDA comparison as planned. Repeat the identical and no-outflow comparisons with the immediate controller and anchored body on CPU for every fit. Use the same sampled donors and paired position exchange. Archive these histories separately, report the two estimates side by side and do not count the CPU runs as new independently trained policies. This check was added after seeing the two results for fit 187117.

## Matched device replay

To separate different draws from arithmetic effects, we took the actual starting state and future draws from each device and copied them to the other one. We kept the weights, 82 competitions from 41 source worlds, two assignments of positions, block length and 512 ticks fixed. The observer compared each chosen command, the occupant IDs before and after each decision and the inherited family labels.

| Source of inputs | Decisions | Different commands | Worlds with a changed identity or family | Mean difference on CPU | Mean difference on CUDA |
|---|---:|---:|---:|---:|---:|
| [CPU](../results/lineage-test/cpu/immediate.anchor.no_export-187117.json.gz) | 966,733 | 0 | 0 of 164 | +1.2195 | +1.2195 |
| [CUDA](../results/lineage-test/immediate.anchor.no_export-187117.json.gz) | 995,997 | 0 | 0 of 164 | −0.7500 | −0.7500 |

The different signs followed the two samples of worlds and subsequent draws. These checks cover the discrete histories for this one fit. Other controllers or continuous measurements may differ across devices. This replay reuses both existing samples and adds no independent observations.

[Observer](../tools/check_lineage_transfer.py) · [Paired results](../results/lineage-test/device.json) · [Transfer API](../FRAMEWORK.md#copy-a-life-and-its-future-draws-between-devices)

```bash
# Compare the archived histories and the saved replay counts on CPU.
python -m unittest tests.test_lineage_transfer
# Recreate all four runs using a CUDA host.
python -m tools.check_lineage_transfer --out results/lineage-test/device.json --reproduce
```
