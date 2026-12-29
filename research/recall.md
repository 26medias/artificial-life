# Which private memory carries a learned escape?

[Artificial Life](../README.md) · [Study 77 in the research log](README.md#77--which-memory-tells-a-creature-to-dodge) · [Glossary of brains and memory](../GLOSSARY.md#brains-and-memory)

> An animal gets hurt. Its next dodge could come from the memory of that object, a change in its body or a general tendency to move after injury. In a simulation we can give a healthy copy just one piece of the injured animal’s past.

Two copies of a body have just been hurt. One keeps its memory. We give the other the contact record of a third copy that benefited from the encounter. Their eyes still see the same surface coming back. Which body gets out of the way?

**The copy that kept its injury record escaped 3,191 times in 3,584 trials. The one given the gain record never escaped.** In the reverse experiment, giving an injury record to a body that had experienced a gain produced 3,171 escapes. The rest of its brain could retain the gain history.

[Exchange one record in the inspector](https://26medias.github.io/artificial-life/inspect.html?record=recall.json) · [Design](recall-design.md) · [Measurements](../results/recall/) · [Original training](escape.md)

![Escape after giving a body different parts of an injury memory, returns after 8 or 96 blank ticks, and first movements after gains and injuries](../results/recall/recall.png)

## What moves with the memory?

The [original experiment](escape.md) suppressed two association pathways together. This time we let both work. After one contact and eight empty ticks, we chose the source of four parts independently. These were the stored contact record, private synaptic weights, recurrent state and regulator state. We tried all 16 combinations with identical images through the first free choice. No more training took place.

The body sees 64 bearings in six spectral bands. It has to estimate motion and recognize material from these measurements. We presented three views of the returning surface from a new direction, then allowed 14 decisions. Staying still would result in a collision. Each pair used the same random numbers to choose actions. Escape means that the surface missed the body through the last decision.

| Which parts carry the injury history? | Four images together | Single images |
|---|---:|---:|
| None | 0% | 0% |
| All except the contact record | 0% | 0% |
| Contact record alone | 88.48% | 20.84% |
| All four | 89.03% | 22.85% |

The first column has zero escapes in all eight combinations that retain a gain record. The other eight combinations range from 88.45% to 89.03%. The similar averages hide differences between individuals. With the injury record alone, **3,114** of the original escapes still happened, **77** disappeared and **57** new ones appeared. Another 336 pairs made contact both ways. This count is a descriptive follow-up.

## Which part matters when the others also change?

Start with the gain history and replace one part at a time. A change can depend on the order. We averaged each part's contribution across all 24 orders, using the same 16 measurements. Each number below is a change in escape rate in percentage points for the four-image controller.

| Part from injury donor | Changed first | Average over orders [95% interval] | Changed last |
|---|---:|---:|---:|
| Contact record | +88.477 | +88.742 [77.325, 98.373] | +89.035 |
| Private synapses | 0 | +0.200 [−0.012, 0.442] | +0.419 |
| Working memory | 0 | +0.088 [−0.556, 0.823] | +0.167 |
| Regulation | 0 | +0.005 [−0.021, 0.040] | 0 |

The planned record versus synapse comparison was **+88.54 points** [76.99, 98.22]. All seven follow-up fits favored the record. The effect of the record was 0.39 points larger [−0.03, 0.89] with injury synapses than with gain synapses, averaging over the other two parts.

The transfer changes what the controller has stored at one moment. It leaves all four systems active when the material returns. This design cannot tell us whether an earlier regulator response helped form the record, or whether a later recurrent response was needed to act on it. Some combinations of memories may be unusual in a normal life.

## Remembering danger and choosing a direction

With four images, the mean chance of moving on the first decision was 77.2% after a gain and 71.1% after injury. Three fits moved more often after injury and four less often. **All seven reversed their mean direction.** The expected step along the line to the surface changed from +.743 to −.505, measured in full motor steps including rest. Mean effort over the first four decisions rose from 2.46 to 3.52 moves, counting through contact only. A body that spends more time clear also has more chances to move.

| Eye | Blank ticks | Same material after injury | New material after injury |
|---|---:|---:|---:|
| Four images | 8 | 89.03% | 0.20% |
| Four images | 96 | 88.90% | 0.22% |
| Single image | 8 | 22.85% | 0.06% |
| Single image | 96 | 22.13% | 0.03% |

After a gain all eight rates were zero. The responses survived a long empty interval, with very little transfer to new material. The store is designed to preserve contacts. No new contacts competed for space during this interval. The experiment supports learned avoidance of a particular material. Evidence for a general state of fear would require other tests.

A [controller with explicit motion and proximity readings](priors.md#swap-parts-of-two-memories) also relied heavily on its records. The two training procedures, bodies and senses differ. Here the ability to write a contact record is programmed, the ability to use it for movement is trained, and the association with a particular material comes from one individual's experience. There is no selection across generations in this test.

## Check the evidence

We reused the eight pairs of controllers from [the original study](escape.md) and tested each on 512 new pairs of histories. The first fit helped develop that protocol. It escaped 62.5% of familiar returns after injury with four images and 24.6% with one image at the short delay. Tables and intervals above use the seven remaining fits. Intervals come from 32,768 paired resamples of fits. Repeated paths, switch orders and branches share observations.

At tick 17 in the [example](https://26medias.github.io/artificial-life/inspect.html?record=recall.json), select bearing 10. The six input bands match but the signed recall changes from −.90079 to +.90079. The second body registers another injury at tick 21. This is the first loss of an escape among 32 pairs from a separate seed, using the development fit.

```bash
python -m alife.experiments.recall --out results/recall --audit
python -m tools.plot_recall
python -m examples.record_recall
```

The audit checks the fitted sources, stored measurements and every summary. The plot command also prints the joint counts for the original and transferred records. To rerun each trajectory on CPU and compare with the archive, replace `--audit` with `--reproduce`. To start a separate run use `python -m alife.experiments.recall --resume`. The [assay](../alife/experiments/recall.py) checks matched physical inputs and full exchanges, and the [switch calculation](../alife/analysis/factorial.py) is also available for other private state partitions.

---

**Related experiment** · [Does a creature recognize who fed it?](visitors.md)
