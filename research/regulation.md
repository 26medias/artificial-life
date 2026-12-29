# An internal signal can change what an individual remembers

[Artificial Life](../README.md) · [Study 12 in the research log](README.md#12--can-a-brief-internal-signal-leave-a-lasting-memory) · [Glossary of brains and memory](../GLOSSARY.md#brains-and-memory)

> The hormone level you can measure at a choice might miss what a hormone did earlier. We can copy a simulated animal during an encounter and change its internal signals for just a moment. A later choice lets us check for a lasting trace.

A private hormonal state can be important at the time of an experience yet tell us little if we examine it later. In some of our trained controllers an intervention on those early signals carried through into the next encounter. The effect varied sharply across fits.

[Protocol](regulation-design.md) · [Intervention code](../alife/experiments/regulation.py) · [Measurements](../results/regulation/summary.json) · [Individual trials](../results/regulation/)

![Changes in encounter probability under timed suppression, signal replay and a working-state transfer](../results/regulation/timing.png)

## A difference between two interventions

In the [previous study](priors.md), after the body experienced a material as beneficial or harmful, we swapped the values in its regulator when a new material appeared. In balanced worlds this changed the paired difference in contact probability by only −.003 on average across the other memory settings. Yet blocking regulation from the start of life moved the intact contrast from −.974 to −.354. That discrepancy motivated the following two tests.

1. At what stage does blocking regulation affect a later decision?
2. How much does it matter **which experience** generated the signals?

Each comparison starts from the same 2,048 paired worlds per fit. A moving surface touches a stationary organism. The outcome differs between branches. At the next tick the body senses that consequence. After eight blank ticks another material appears. Measure contact within 14 ticks. In the tables, negative values mean the organism approached a new material more readily after injury. Positive values mean it approached more readily after benefit.

## Timing of the intervention

The controller integrates sensory frames, updates four regulatory concentrations and uses them in its recurrent and motor networks. Suppression sets fresh drives and concentrations to zero at selected ticks. The prior tick's levels can still affect attention and plasticity on the first suppressed tick. The readout below is the mean contact contrast across five fits in each group. All comparisons use frozen weights.

| Suppressed ticks | Balanced | Balanced, unanchored | Clustered | Independent |
|---|---:|---:|---:|---:|
| None | −.965 | −.934 | .968 | .007 |
| Before feedback, 0–5 | −.910 | −.773 | .942 | .006 |
| Feedback and delay, 6–13 | −.445 | −.492 | .776 | .006 |
| Feedback, 6–7 | −.741 | −.779 | .870 | .006 |
| Remainder of delay, 8–13 | −.700 | −.538 | .830 | .006 |
| New approach, 14–27 | −.892 | −.788 | .959 | .007 |
| Entire history, 0–27 | −.351 | −.422 | .737 | .006 |

For the three groups with a substantial initial contrast, suppressing regulation between contact and test had a larger effect on average than suppressing it on the return. The effects of different time periods need not add. In the balanced group a full block changed the contrast by less than .006 in fit 503 and by more than .98 in 509 and 541. All tests were also run with the **original material**. No group mean shifted by more than .002 on this familiar contrast. The [full measurements](../results/regulation/summary.json) include the combined windows and first propulsion.

## Keep regulation active and change the donor

Record a trajectory before the new surface appears. In the second run supply only the concentrations and held secretion rates for ticks 6–13. The body still senses the original consequence. No replay extends to the test. Self-replay produced exactly the same private state as the normal history in all 20 fits. A complete timed block also reproduced the existing continuous intervention.

| Source of the replay | Balanced | Balanced, unanchored | Clustered | Independent |
|---|---:|---:|---:|---:|
| Same outcome in another world | −.966 | −.933 | .967 | .006 |
| Average of both histories | −.792 | −.904 | .925 | .006 |
| Opposite outcome in the same world | −.763 | −.854 | .822 | .006 |
| Opposite, first two channels only | −.765 | −.926 | .823 | .006 |
| Opposite, other two channels only | −.956 | −.863 | .968 | .007 |
| Working state from opposite replay, all else intact | −.766 | −.884 | .831 | .006 |

The first two drives have auxiliary training targets related to recent benefit and injury in the hybrid. In the balanced and clustered hybrid groups those two channels reproduce most of the average response to full opposite replay. In the unanchored group no channels have targets. Here channels three and four have a larger effect. The channel pairs have different decay rates and cross-inhibition patterns, so the last comparison cannot be explained by the training targets alone.

### Two fits with similar behavior use different pathways

| Balanced fit | Normal | Complete block | Opposite replay | Transferred working state |
|---|---:|---:|---:|---:|
| 503 | −.988 | −.982 | −.981 | −.981 |
| 509 | −.989 | −.0005 | −.962 | −.966 |
| 521 | −.985 | −.773 | −.927 | −.936 |
| 523 | −.883 | .002 | .006 | .005 |
| 541 | −.983 | .001 | −.950 | −.952 |

**Fit 509** loses almost all discrimination under a block, yet the wrong internal signal still supports the behavior. A dependence on the ordinary level or timing of activity could explain this. In **fit 523**, opposite replay raises the probability of approaching a new material after a benefit from .114 to 1.000. After injury it changes only from .997 to .994. The controller approaches nearly everything. The sign of its overall behavior does not meaningfully reverse.

To test whether the replayed effect can be carried by working state, keep all original values at the start of the test except the recurrent cell's state. Replace just that state with its value after opposite replay. In fit 523, the change in contact contrast is .888 compared with .889 after the full replay. The mean opposite-replay change of .203 across the five balanced fits falls to .031 if we remove 523. The individual result is informative precisely because it is unusual.

A response that reaches a ceiling can conceal more subtle motor effects. For example, in the balanced group the mean contrast in initial radial propulsion moves from −1.227 to −.837 under opposite replay. Transferring only working state gives −.844. The other groups and paired uncertainty are available in the measurements.

## What this establishes

In this assay the timing and source of an internal signal can affect later actions through the recurrent state. An intervention at decision time alone can miss that role. A dependence on all activity can also overstate the need for information about the particular experience. The model includes other paths from a bodily consequence to working state. Blocking or mixing selected channels may push the system outside its usual operating conditions. The results are evidence about a trained mechanism under specific interventions. They do not establish a subjective emotion or an evolutionary origin.

## Reproduce

The [scoped intervention](../alife/analysis/interventions.py) counts calls to a neural module, replaces named outputs only during the requested ticks and removes its hook on exit. Each controller invokes this regulator exactly once per decision. The experiment uses seed 872159 and the 20 published policies. To replay it without CUDA, omit `--device cuda`.

```bash
python -m alife.experiments.regulation --device cuda
python -m alife.experiments.regulation --audit --out results/regulation
python -m tools.plot_regulation
```

Each compressed file contains two signs × 2,048 worlds for every stimulus and intervention. Store binary contacts and radial projections rounded to millionths. The audit recalculates every paired effect from those records. The figure uses Matplotlib. See the [design](regulation-design.md) for the ordering of interventions.

---

**Related experiment** · [Can a close call affect what an animal does next?](aftereffect.md)
