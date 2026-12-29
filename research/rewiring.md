# Can an individual learn the link between its own senses?

[Artificial Life](../README.md) · [Study 60 in the research log](README.md#60--can-each-animal-learn-how-its-own-nose-is-wired) · [Glossary of learning](../GLOSSARY.md#learning)

> Imagine every newborn’s nose wired in a different order. The only hint about what an odor belongs to is which sights and smells arrive together. Each individual has to learn its own connections.

**Yes, under a fixed physical relation between appearance and odor.** After 64 scenes, bodies identified the effect of a new material by smell in **67.5%** of probes. Giving each body exactly the same views and smells with the timing scrambled yielded **50.4%**. Changing how the smell receptors connected to the brain brought performance back to chance. The bodies could learn again.

[Protocol and pilot](calibration-design.md) · [Private update](../alife/neural/pairing.py) · [Experiment](../alife/experiments/rewiring.py) · [Batch measurements](../results/rewiring/batches.json.gz) · [All estimates](../results/rewiring/summary.json)

![Learning curves for matched and mismatched observations, recovery from a change in wiring and a transplant control](../results/rewiring/rewiring.png)

## Two kinds of learning

An individual starts with 54 zero synapses. Over a series of independent scenes it sees moving surfaces, samples the surrounding chemicals and adjusts the weights to predict six visual measurements from nine chemical ones. Each individual gets a random order of the chemical channels. No other body's measurements enter the update. There are no contact outcomes during this phase.

To test that map, give a copy of the individual two new experiences in light. One material helps and another hurts. The copy records each visual pattern and its effect. When one of the materials returns in a new mixture, the body gets only smell. Its private weights predict a visual pattern. That prediction queries the two memories. The original individual never sees the test scenes.

The learning rules, array averages and memory readout are supplied. Both the projection and the two contact records are private acquisitions. This test starts without the shared [trained encoders](coincidence.md).

## What the measurements show

We simulated 8,192 individual histories, each with two return probes. The main paired difference was **+17.09 percentage points** (95% interval +16.27 to +17.91). We kept all lives, scored ties as half correct and resampled 64 complete batches of 128 lives together 32,768 times. Intervals are pointwise and describe variation in the sampled histories.

At the slower rate, two simultaneous observations already gave 58.0% correct, eight gave 63.5% and 32 gave 66.7%. With odor observations exchanged within each pair of scenes, accuracy stayed between 49.6% and 50.5% at every checkpoint.

The sign score can credit a very weak preference. At 64 scenes, the mean recalled effect multiplied by the true sign was .119 with simultaneous observations and .005 with swapped odors. The paired body averaged .352 on the stricter product of both sign scores, against .102 for the control. The two return probes share the same background. A body that gives the same confident answer twice gets one sign right and a zero product.

### Is the map personal?

| Weights or test | Correct effect | 95% interval |
|---|---:|---:|
| Own map | 67.52% | 66.96–68.08% |
| Another individual's map | 49.91% | 49.50–50.32% |
| Same donor, rows matched to the recipient | 67.81% | 67.30–68.30% |
| Direct visual probe | 79.85% | 79.32–80.37% |

Only the experimenter knows how to reconnect the donor's synapses to the corresponding chemical inputs. Once reconnected, the difference between the individual's own map and the donor's was −.29 points (−.75 to +.16). The bodies learned a relationship that transferred between individuals with compatible wiring. The donor's experience did not need to include the test materials.

### Can it recover after a change?

After 64 scenes, change the receptor connections without a warning. Continue learning from fresh scenes. Leave the old weights in place. A matched branch keeps its original connections.

| Update rate | Just after change | 8 further scenes | 16 | 32 | 64 | Unchanged after 64 further scenes |
|---|---:|---:|---:|---:|---:|---:|
| .1 | 50.3% | 54.0% | 57.9% | 63.2% | 66.7% | 68.0% |
| .5 | 50.1% | 60.6% | 64.8% | 66.8% | 67.0% | 67.1% |

The higher rate gained 6.87 points over the lower rate after 16 new scenes (+6.26 to +7.50). By 64 scenes the difference was +.25 points (−.26 to +.75). With unchanged wiring, the higher rate finished .93 points behind (−1.34 to −.53). These are two fixed rates chosen after a pilot. An individual never chooses its own rate in this test.

### Which scenes are hard?

| Return scene | Simultaneous | Swapped |
|---|---:|---:|
| Only the returning surface | 93.6% | 50.9% |
| Return one tick before contact | 80.2% | 51.0% |
| Smaller body, 32 rays and three chemical sites | 68.4% | 50.4% |
| Flow carries the scent | 67.7% | 50.3% |
| Ordinary return at three ticks | 67.5% | 50.4% |
| Ten surface slots | 58.9% | 50.2% |
| Five ticks before contact | 58.5% | 50.3% |
| Unrelated materials | 50.1% | 50.2% |
| Missing return surface | 50.0% | 50.0% |

Each probe uses the slower projection learned over 64 scenes. Clutter and distance cost more accuracy here than reducing the number of receptors. Losing the returning surface makes the two queries identical.

These are controlled four-frame encounters with a common emission law. The channel change is a permutation. Neither nerve growth nor a change in chemical physics was simulated. The learner has no need to decide when to sample. It remains open whether a freely moving body will encounter useful evidence, especially when an odor comes from a surface that is already gone.

## Reproduce

Use the [CPU setup](../README.md#reproduce). Set the thread count for these small operations.

```bash
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
python -m alife.experiments.rewiring
python -m tools.plot_rewiring --root runs/rewiring
python -m alife.experiments.rewiring --out results/rewiring --audit
python -m alife.experiments.rewiring --out results/rewiring --reproduce
python -m unittest tests.test_pairing tests.test_rewiring
```

The audit reconstructs the estimates from archived batch means. The last simulation command regenerates all observations and checks each recorded batch and every estimate for exact equality in the recorded CPU configuration. The tests also check the private update and experiment invariants on CUDA when available.

---

**Related experiment** · [Can a moving animal teach itself to recognize smells?](twilight.md)
