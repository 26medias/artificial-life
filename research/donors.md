# What makes a body's own sensory experience useful?

[Artificial Life](../README.md) · [Study 61 in the research log](README.md#61--can-a-moving-animal-teach-itself-to-recognize-smells) · [Glossary of learning](../GLOSSARY.md#learning)

> The animal has one short day to learn which sights go with which smells. It can move, so it chooses some of the examples it learns from. We can copy it at dusk and switch off just the connections it formed that day.

In the [moving-body study](twilight.md), a body could borrow another individual's learned connection between sight and smell. The borrowed weights worked nearly as well with unfamiliar materials but earned less in the recipient's original world. Was the body learning about its own movements or its surroundings?

**Recognizing the same materials mattered. Active movement during learning added little that we could detect.** Even a body forced to rest during the day acquired a useful connection in this world. Surfaces still moved toward it.

[Follow-up design](donors-design.md) · [Code](../alife/experiments/donors.py) · [Measurements](../results/twilight/donors/) · [All estimates](../results/twilight/donors/summary.json)

![Return after swapping the physical signatures and the path, compared with alternative movement histories](../results/twilight/donors/donors.png)

## Repeat the same day with different materials

We recorded two lives and replayed each action sequence with both sets of four material signatures. Changing the signatures affected appearance and chemical emissions. The sequence of material indices, motion, optical noise and contact effects stayed fixed. We checked every position, contact and outcome. Repeating the original sequence reproduced the weights exactly from local measurements.

At nightfall the recipient kept its original surroundings, contact records, motor, internal state and action draws. We changed only the 54 sensory synapses. The experimenter corrected the chemical input order when moving weights between bodies. The bodies had no access to this information.

| History used to acquire the weights | Own four signatures | Donor's four signatures |
|---|---:|---:|
| Recipient's releases, positions and contacts | +.0751 | +.0063 |
| Donor's releases, positions and contacts | +.0512 | +.0069 |

The table gives net return over the same 48 dark ticks. Each gain is worth one, each injury costs one and each movement costs .016. A zero map gave −.0222.

- **Keep the same materials and change the history.** The original history earned .0239 more (95% interval .0100 to .0423). This was the primary comparison. With the donor's materials, the advantage for the original history was −.0006 (−.0096 to +.0079).
- **Keep the same history and change the materials.** The original materials earned .0688 more on the recipient's path (.0532 to .0861) and .0443 more on the donor's path (.0300 to .0591).
- **Interaction.** Matching the history was worth .0245 more with familiar signatures than with the donor's signatures (.0072 to .0489). A body's encounters can emphasize particular materials. The result does not by itself identify which aspect of the history matters.

## Did the particular movements matter?

We changed how the body moved in daylight while keeping the original release schedule and signatures. Only the resulting map went into the recipient at nightfall. The daylight measurements describe how the map was acquired. Daylight costs are excluded from the night comparison.

| Daylight decisions | Gains | Injuries | Moves | Recipient's dark net | Original minus alternative, 95% interval |
|---|---:|---:|---:|---:|---:|
| Original | 1.663 | 1.239 | 10.53 | +.0751 | — |
| Same motor, new random draws | 1.671 | 1.237 | 10.53 | +.0754 | −.0003 [−.0054, +.0062] |
| Shift all actions by 24 ticks | 1.433 | 1.333 | 10.53 | +.0706 | +.0045 [−.0036, +.0124] |
| Force rest | 1.587 | 1.585 | 0 | +.0706 | +.0045 [−.0041, +.0121] |
| Hide contact feedback from the motor | 1.589 | 1.590 | .36 | +.0696 | +.0055 [−.0035, +.0135] |

The movements changed daytime outcomes. Forcing rest cost the body about a third of an extra injury. But with surfaces regularly launched toward the body, even resting exposed the receptors to useful combinations. All four intervals for differences in later performance include zero. A habitat where information must be sought could produce a different result.

## Scope and reproduction

The study used 2,048 new lives per motor. Tables average the seven follow-up motors. Motor 167011, used in early development, is separate. Its net was +.1886 with its own map, +.1630 with familiar signatures on the donor path, +.1135 with donor signatures on its own path and +.1063 with the full donor map. All seven follow-ups had positive primary differences. Pointwise intervals resample the seven trained motors jointly across conditions 32,768 times. The number of independent training runs limits the precision of these estimates.

The [CPU setup](../README.md#reproduce) supports the tests and audit. The original evaluation and a repeat on CUDA matched every archived action digest and count. Other devices or versions may differ numerically.

```bash
python -m unittest tests.test_donors
python -m alife.experiments.donors --out results/twilight/donors --audit
python -m tools.plot_donors
python -m alife.experiments.donors --device cuda --out results/twilight/donors --reproduce
python -m alife.experiments.donors --device cuda
```

---

**Related experiment** · [Does learning to connect sight and smell help a family survive?](daylight.md)
