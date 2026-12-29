# What remains after a surface approaches and disappears?

[Artificial Life](../README.md) · [Study 55 in the research log](README.md#55--can-a-close-call-affect-what-an-animal-does-next) · [Glossary of brains and memory](../GLOSSARY.md#brains-and-memory)

> A close call can be over by the time an animal has to decide whether to approach something else. Here we can wait until the first object has left the eye’s recent pictures, then exchange just the lingering internal signals.

A familiar surface moves toward a body that it once hurt, then vanishes before touching it again. The body waits. A new surface appears elsewhere. Does the earlier approach change what it will do?

**The first choice still depended on the earlier path after the retinal images had cleared.** The size and even the direction of the change varied between trained controllers. Switching their hormone signals between matched histories had a much smaller average effect than changing the history itself.

[Design and pilot](aftereffect-design.md) · [Conditioned escape](escape.md) · [Replay code](../alife/analysis/crossover.py) · [Measurements](../results/aftereffect/)

![Delay, differences across controllers and direction of movement when a new surface appears](../results/aftereffect/aftereffect.png)

## Give the same body four different pasts

1. Force a single initial contact. Give one copy a gain and the other an injury. Leave eight empty ticks.
2. For each copy, show the familiar material approaching or retreating over four images that end in the same view. It disappears without touching the body.
3. Keep the body still. After a gap, offer it the same view of a new surface and measure the probabilities of its nine possible actions. In a separate branch show it the old material in the new direction.

We tested the actors from the [escape study](escape.md) without changing any weights. At each test, all four histories had identical receptor measurements. After three empty frames, even the four-image eye had no image of the earlier surface when it processed the new one. Private neural state, associations and regulatory outputs could still differ.

For each action subtract its probability after retreat from its probability after approach. Then subtract the change following a gain from the change following an injury. This **interaction** removes a response to motion that is identical after either outcome. Its magnitude is half the sum of the absolute values across the nine commands. The scale runs from zero to two. A value of .02 can reflect a shift of two percentage points from one command to another in one branch. It is not a collision rate.

## Switch only the regulatory outputs

Each tick we recorded the four concentrations and their secretory drives. While presenting an approach, we could play back the values from the corresponding retreat and vice versa. The input history, attention and working memory evolved in response. Replaying the body's own signals reproduced every original motor probability exactly.

Averaging the effect of changing the regulatory signals under both presentations gives the regulatory component. The [design](aftereffect-design.md#intervene-on-the-regulator) gives the complementary component and the calculation. The signed vectors add exactly. Their magnitudes can overlap or cancel. A ratio of magnitudes would not identify a fraction of behavior caused by hormones.

| After three empty frames with a new material | Four images | Single image |
|---|---:|---:|
| Total interaction magnitude | .02361 [.00696, .04795] | .00049 [.00026, .00073] |
| Component from switching regulatory outputs | .00246 [.00106, .00397] | .00047 [.00017, .00093] |
| Component from changing the view with outputs fixed | .02232 [.00633, .04631] | .00038 [.00013, .00072] |
| Total with both association pathways muted | .00187 [.00058, .00341] | .00024 [.00018, .00030] |
| Trials with total magnitude above .01 | 39.3% | .6% |

The first two entries for the four-image eye were the primary measurements. In the separate muting experiment we suppressed recall and the plastic map from the start of the presentation. Other private state, including the earlier imprint of contact, could remain. Both regulatory replay and muting can produce states a trained controller seldom visits.

| Empty frames | Four, total | Four, regulatory | Single, total | Single, regulatory |
|---:|---:|---:|---:|---:|
| 0 | .07810 | .01228 | .00154 | .00219 |
| 1 | .03596 | .00532 | .00098 | .00112 |
| 3 | .02361 | .00246 | .00049 | .00047 |
| 7 | .00920 | .00069 | .00027 | .00014 |
| 15 | .00372 | .00050 | .00022 | .00016 |
| 31 | .00165 | .00044 | .00015 | .00022 |

## Does that mean the organism became wary?

The signed interaction in the probability of moving was **−1.22 percentage points** [−4.04, +.87] with the four-image eye. Expected motion toward the new material changed by −.0121 of a step [−.0389, +.0080]. The sign varied across fits. Some became more likely to move toward the unfamiliar surface.

| Seed | Four, total | Four, regulatory | Single, total | Single, regulatory | Four, change in movement probability (points) |
|---|---:|---:|---:|---:|---:|
| 161011, pilot pair | .00025 | .00007 | .00088 | .00041 | −.02 |
| 161017 | .02326 | .00258 | .00074 | .00061 | +2.13 |
| 161029 | .02569 | .00328 | .00048 | .00018 | −2.56 |
| 161037 | .00458 | .00088 | .00011 | .00012 | −.42 |
| 161049 | .00046 | .00015 | .00084 | .00032 | +.02 |
| 161061 | .00384 | .00032 | .00092 | .00176 | −.23 |
| 161071 | .01699 | .00589 | .00013 | .00011 | +1.45 |
| 161079 | .09046 | .00413 | .00024 | .00023 | −8.93 |

For the four-image controllers, after injury alone the average total variation between the two subsequent choices was .01941. After gain it was .00627. Their respective mean movement probabilities were 16.09% after approach versus 16.77% after retreat following injury, and 16.44% versus 15.91% following gain. The mean largest absolute concentration difference was .01688 after injury and .05170 after gain. A larger chemical change could accompany a smaller change in the action distribution.

For the single-image controllers the corresponding total variations were .00025 and .00043, despite concentration differences of .03461 and .12822. Those controllers moved on fewer than 1% of first decisions in all four conditions. Their near-certain rest leaves limited room for a further reduction.

Showing the **familiar** material at test raised the interaction magnitude to .07433 [.04465, .11119] with four images and .00684 [.00537, .00856] with a single image. The corresponding regulatory components were .00305 and .00556. The body could still use the remembered identity of that material.

The experiment demonstrates a temporary change in choice after an interrupted encounter. Strong associations, saturation of the motor probabilities and a recurrent record of the previous scene could all contribute. A consistent generalized withdrawal, a survival benefit and an internal state that deserves the name fear remain open questions.

## Reproduce

Each controller received 1,024 matched cases from the same two independent scene seeds. We held the pilot pair apart. Intervals use 32,768 paired resamples of the remaining seven fits. The [stored reports](../results/aftereffect/) contain controller means, frequencies above .01 and an aggregate [summary](../results/aftereffect/summary.json). The audit reruns all presentations and interventions on CPU and requires equality with the stored measurements, including software and device metadata.

```bash
python -m alife.experiments.aftereffect --out results/aftereffect --audit
python -m tools.plot_aftereffect
python -m alife.experiments.aftereffect --resume
```

The last command writes a separate experiment under `runs/aftereffect`. Use `--seeds 161017 --modes history` to run one fitted controller.

---

**Related experiment** · [How long does a creature keep acting hungry after a meal?](after-hunger.md)
