# Predictability changes which memories are worth maintaining

[Artificial Life](../README.md) · [Study 11 in the research log](README.md#11--is-memory-worth-the-energy-it-costs) · [Glossary of evolution](../GLOSSARY.md#evolution)

> More room for memories may help an animal avoid a second injury. In this world keeping each extra record also uses energy that could support a child. We let the size of the memory pass from parent to offspring.

When a material reliably helps or hurts, descendants inherit space for more associations. When each encounter has an independent consequence, the same starting population shifts toward smaller stores. In new worlds with the same frozen controllers, the difference was **1.87 entries** on a scale from zero to eight.

[Design and hypotheses](capacity-design.md) · [Follow a family](https://26medias.github.io/artificial-life/inspect.html?record=community-503.json) · [Population records](../results/capacity/raw/) · [Independent worlds](../results/capacity/replication/)

![Change in capacity, final inherited traits under four controls and survival of focal families](../results/capacity/selection.png)

## From a trained policy to a population

The five [hybrid movement controllers](approach.md) were trained in single-body environments with aimed releases. Keep their weights fixed and place nine founders in a larger community with drifting materials, competitors, occlusion, exhaustion, injury, reproduction and aging. The first body to touch a material consumes it. Materials replenish. The controller sees surfaces, contact and its bodily feedback. It gets no individual identifiers, kin information or hint of a surface's effect. The [shared habitat](../alife/habitats/commons.py) debits a maintenance cost of .0008 energy per expressed memory entry every tick.

In each world the nine founders each have a different storage capacity, from zero to eight, in random order. The mean is four. A second independent permutation supplies a neutral marker. On reproduction each count can vary by one step with probability .2 in total, with clipping at the boundaries. Newborns inherit capacity. They have no experiences, private weights or active recurrent state from their parents. Even at zero capacity the other private learning mechanisms remain available.

In **stable worlds**, two materials help and two hurt for all 2,100 ticks. In **random worlds**, each new disc gets an independent consequence. Each of five policies faces 128 matched worlds per condition. The same world indices and exogenous draws recur across policies. What bodies actually consume depends on their actions. There is no trainer or explicit reward for memory at this stage.

## Population outcomes

The means below give each surviving world equal weight within a fit and then each fit equal weight. The paired difference uses only worlds still occupied under both laws. The survival counts are out of 640 runs per law. The paired difference can therefore differ from subtracting the two marginal means.

| Condition | Stable | Random | Paired difference | Range across fits | Occupied, stable | Occupied, random |
|---|---:|---:|---:|---:|---:|---:|
| Paid, inherited | 4.630 | 2.759 | 1.881 | 1.279 to 2.808 | 640 | 629 |
| Redraw at birth | 3.955 | 3.980 | −.027 | −.129 to .082 | 640 | 629 |
| Inherited, no charge | 5.552 | 4.292 | 1.260 | .687 to 2.367 | 640 | 638 |
| Inherited, recall blocked | 2.170 | 2.157 | .020 | −.381 to .245 | 557 | 555 |

Redrawing newborns' capacity largely eliminates the gap. Preventing use of stored associations while maintaining the fee also leaves little difference and more extinction. The no-charge result in random environments varies substantially across fits. Even an uninformative recollection can change movement, contact rates and exposure to other opportunities.

To count extinct worlds as zero, total the capacity of *all* living individuals per initial founder. For paid inherited memory this gives 7.315 entries per founder in stable worlds and 3.944 in random worlds. A population can have more individuals than founders. The final mean living population was 14.45 versus 13.35 out of 18 possible slots. The population reached the limit on 24.9% and 17.3% of ticks respectively. Mean generation depth among living individuals reached 13.39 and 15.10. Capacity is a limit. Actual occupied entries averaged only 2.31 and 1.64.

### Which individuals contributed?

For each census-to-census change in the living mean, account separately for who became a successful parent, who died, and how the newborn values differed from the accepted parents. The [accounting identity](capacity-design.md#accounting) is checked at the end for every surviving population along with population size, occupancy and energy conservation.

| Contributions summed over time | Stable | Random |
|---|---:|---:|
| Successful parents | +.604 | −.519 |
| Deaths | +.075 | −.815 |
| Transmission including mutation | −.049 | +.093 |
| Total change from four | +.630 | −1.241 |

In stable worlds the rise was mainly associated with disproportionate reproduction. In random worlds individuals with larger stores both reproduced less and were overrepresented among deaths relative to the living pool. The contributions can include chance and lineage effects. They cannot assign the change to a particular neural operation.

## A surprising neutral result led to a replication

Surviving populations retained on average only 1.27 founder lineages in stable worlds and 1.13 in random ones. The marker has no behavioral or metabolic effect, yet it too showed a positive gap in all five fits. Reversing neutral marker orientation independently for each world index while retaining the same orientation across policies yielded an absolute difference at least as large in 1,650 of 131,072 draws. This exploratory diagnostic prompted a larger test with seed 893933.

**The gap for memory replicated. The neutral shift shrank.** Repeat the paid inherited experiment with 512 fresh worlds per fit and law. The new sample supplies 2,495 matched surviving pairs. Of 2,560 runs under each law, 2,557 stable and 2,498 random populations survived. Mean capacities of surviving populations were 4.676 and 2.803. The five paired gaps ranged from 1.526 to 2.578.

| Paired difference | Initial worlds | 95% interval | Fresh worlds | 95% interval |
|---|---:|---:|---:|---:|
| Memory capacity | 1.881 | [1.698, 2.063] | 1.867 | [1.772, 1.963] |
| Neutral marker | .364 | [.079, .643] | .043 | [−.102, .192] |

Each interval resamples world indices jointly across the five policies and both laws, with 16,384 bootstrap draws. It describes sampling different worlds for the **same policies**. Reusing the same independent variable draws across policies means that many individual runs do not count as independent replications. Variation from retraining is outside these intervals.

Weight each original founder's capacity by its family's final representation, ignoring changes since founding. This gives gaps of 1.883 and 1.904 across the two samples. Much of the difference can come from sorting existing families. Permuting the nine original labels per world gave central 95% ranges of [−.309, .310] and [−.155, .155] for an arbitrary immutable label. These are conditional comparisons on the observed families. Changing actual capacity would change the family trees. [Original diagnostics](../results/capacity/founders.json) and [repeat](../results/capacity/replication/founders.json) retain all comparisons, including the unusual first marker result.

## Change one founder

Place a single founder of each candidate capacity among eight competitors with capacity four. Disable mutation. Use a new set of 512 worlds per policy and law. Match initial positions and random draws across capacities. Count all members of that founder's lineage still living after 200 ticks, including the original if alive. A lost family counts as zero.

| Focal capacity | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Stable | 1.328 | 1.847 | 2.059 | 2.131 | 2.094 | 2.020 | 1.966 | 1.902 | 1.847 |
| Random | 1.967 | 2.243 | 2.190 | 2.100 | 1.966 | 1.874 | 1.807 | 1.735 | 1.679 |

The planned comparison of four versus zero gives **+.766 living family members** in stable worlds across the five fits (range +.645 to +.809). The original founder gained 2.65 additional benefits, incurred 1.48 fewer injuries and survived for 17 additional ticks on average. In random worlds the difference in lineage size was −.001 (range −.275 to +.203). The original founder still lived 8.67 ticks longer on average. An individual's longevity and a family's representation can diverge.

The highest observed means were at three and one entries respectively. A short test at one starting frequency cannot establish a stable evolutionary optimum. In particular, the apparent advantage of one entry in random worlds suggests a further test of movement and contact rates. It cannot mean the organism learned the consequence of a truly independent future draw.

## Scope and reproduction

This is selection on an explicit biological cost and an inherited limit in a previously trained controller. The original learning circuits, fees and competition rules were designed. The study does not show the spontaneous origin of associative learning. The mean change is meaningful within these conditions. It need not transfer to more kinds of material, different sensory bodies or other resource regimes.

Use [the design](capacity-design.md) for both simulation commands, calibration choices and the separate follow-up plan. To verify the published histories locally, use the following. Plotting requires Matplotlib.

```bash
python -m tools.audit_capacity
python -m tools.audit_capacity --root results/capacity/replication/raw --inherited-only
python -m tools.founder_effects
python -m tools.founder_effects --root results/capacity/replication
python -m tools.plot_capacity
python -m examples.community
```

The [original summaries](../results/capacity/summary.json) include the 40 population conditions and ten sets of individual interventions. The [replication](../results/capacity/replication/summary.json) covers only paid inherited memory. The [inspector](https://26medias.github.io/artificial-life/inspect.html?record=community-503.json) shows a separate 400-tick example on CPU. Select a newborn to trace its founder and inspect how many associations it has stored since birth.

---

**Related experiment** · [Can evolution change what looks familiar?](recognition.md)
