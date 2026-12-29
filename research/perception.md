# Sensory compression and transfer

[Artificial Life](../README.md) · [Study 02 in the research log](README.md#02--what-does-a-smaller-picture-leave-out) · [Glossary of senses](../GLOSSARY.md#senses)

> Imagine blurring a panorama until a fast, faint shape disappears. In this simulation a creature’s eye turns many readings into a shorter message. Can we tell which important details it loses by measuring how well it redraws the view?

**Question.** Does a compact local code preserve cues needed for behavior once the habitat changes?

We compare an eight-dimensional pointwise neural code with eight-component principal component analysis (PCA) on the same 12 input channels. Include a fixed training-mean predictor and uncompressed observations. The encoder never receives an object class or an action target. Each ray retains its angular location. These dimension counts measure feature compression per ray, not compression across locations.

## Evaluation plan

Use two distinct tests. First compare reconstruction error per channel in held-out scenes and in a resource competition experiment. Then feed each reconstructed field to the *same* designed controller and compare integrated energy uptake over matched initial worlds. Lower reconstruction error need not imply a more useful representation. An observation that carries little squared error could still determine the action. The paired outcome is intake relative to raw sensing. Also measure intake under the fixed mean, which removes the directional signal.

The controller is a deliberately simple positive control for directional information. It weights thrust using only the local concentration readout and controls its aperture from energy. We do not use this controller to claim discovery of resource seeking. The energy and intake signals remain outside the codec in every condition.

## Sensor specification

The planar reference instrument has 48 evenly spaced rays. Its channels are proximity, three light-scaled reflectances, closing motion, transverse motion, hardness, glow, light, local chemical intensity, touch and projected self-motion. A motion estimate at an empty ray is zero. Sensors sample the chemical field at a radius of 0.17 regardless of optical occlusion. Hardness and glow are continuous material properties set by each experiment. They have no universal behavioral meaning.

This instrument is one choice of body. Other sensors can have different channel counts, fields of view, spatial dimensions and sample locations. The [generic codec](../alife/neural/encoding.py) shares parameters across samples. The neural reference is 12 → 8 → 24 → 12 with tanh on both hidden layers. Its encoder is the first layer plus tanh. Training uses 5,500 synthetic panoramas with 18 random surfaces each. The last 500 panoramas are held out. A split at the panorama level avoids distributing adjacent rays from one scene across train and test. The PCA and mean controls fit the same training subset.

## Follow-up design

In the first comparison the neural code reconstructed held-out synthetic scenes more accurately than PCA but lost that advantage in crowded dim worlds. Crossing illumination and density suggested a larger effect of density on neural error. Test whether the decrease transfers to a new material and whether experience with a different intermediate density helps.

Use five paired training seeds. Keep network size, initial weights and 1,800 updates of 1,024 rays fixed. Compare synthetic training against replacing a quarter of the training pool with unlabeled samples from 12-body worlds in intermediate light (0.71). Evaluate the mixed case against pure synthetic training in new crowded worlds at light 0.55, first with the familiar material, then with a new material. Recheck the old synthetic test to measure any cost. Include PCA on the corresponding pools. The primary measure is mean ray reconstruction error. As a diagnostic, count false negatives and positives for a close, approaching surface (normalized proximity over 0.5 and normalized closing speed over 0.15). Use the raw measurements as reference. Thresholds are analyst choices and never enter training. This tests a possible downstream consequence of error, without asserting these surfaces are dangerous.

A second follow-up tests a change to the calibration pool. Randomize each individual's five material parameters uniformly on [0,1] in the calibration habitat. Match physical trajectories and ray sampling exactly to the single-material arm. Also score all three training conditions on a held-out randomized population. The original five seeds and two earlier conditions remain in the report. Because the reference controller uses only energy and chemical intensity, it follows exactly the same trajectory with different material properties under raw sensing. This permits counterfactual scoring on the same geometry. This is an exploratory follow-up after viewing the first two conditions.

## Transfer results

The [reference model](../alife/assets/retina.json) trained on synthetic scenes only. All errors below are mean squared errors across 12 channels per ray. The same raw trajectories supply each model's reconstruction test. The independent behavioral runs start from the same 64 worlds per condition and run for 128 ticks. The mean intake sums all receipts in a world and divides by the starting population. The ± column reports the standard error of *paired world differences* in intake. It measures world variation for this one model. Adjacent rays and repeated ticks are correlated.

| Scene | Mean MSE | PCA MSE | Neural MSE | Neural MSE on hits | Raw intake | Mean intake with no directional signal | Neural minus raw ± SE |
|---|---:|---:|---:|---:|---:|---:|---:|
| Synthetic test | 0.080185 | 0.004618 | 0.001471 | 0.002405 | — | — | — |
| 5 bodies, light 0.92 | 0.087539 | 0.004065 | 0.002980 | 0.027522 | 1.0290 | 0.2096 | +0.00217 ± 0.00047 |
| 5 bodies, light 0.50 | 0.082165 | 0.001365 | 0.003059 | 0.028277 | 1.0290 | 0.2096 | −0.00184 ± 0.00100 |
| 24 bodies, light 0.92 | 0.093299 | 0.010310 | 0.013151 | 0.027987 | 1.0328 | 0.1989 | +0.00414 ± 0.00075 |
| 24 bodies, light 0.50 | 0.076918 | 0.003805 | 0.013282 | 0.028269 | 1.0328 | 0.1989 | −0.00676 ± 0.00186 |

The crowded worlds have many more occupied rays (47% vs 11%). The per-hit neural error barely changes. A change in the mixture of occupied and empty rays explains much of the fourfold increase in aggregate error. The positive control still obtains within 0.7% of raw intake in all four conditions, including in the crowded dim case where the model misses **84.5%** of close approaching rays. A behavioral readout dependent on a single well-preserved signal can conceal substantial errors in the rest of a sense. No survival value or learned behavior is implied by that readout.

## Counterfactual calibration results

Each cell below gives **mean squared error / miss rate / false positive rate**. Miss rate uses all approaching rays as the denominator. False positive rate uses all other rays. The neural rows average five training seeds equally, paired by model initialization. PCA is deterministic for each pool. The three material tests use identical geometry, with exactly 12,022 approaching rays among 294,912 measurements in each case. A regression check verifies equality of every non-material channel. The held-out synthetic scenes have 2,893 approaching rays out of 24,000.

| Training pool | Model | Synthetic test | Familiar | Novel | Randomized |
|---|---|---:|---:|---:|---:|
| Synthetic | PCA | .00462 / 2.5% / 0.9% | .00411 / 0.7% / 0.4% | .00575 / 3.8% / 0.7% | .01368 / 2.6% / 0.8% |
| Synthetic | Neural | .00205 / 2.4% / 0.5% | .00991 / 45.8% / 0.1% | .02377 / 62.5% / 0.2% | .02681 / 50.4% / 1.1% |
| 25% familiar | PCA | .00487 / 2.7% / 0.9% | .00225 / 0.8% / 0.5% | .00892 / 5.2% / 0.5% | .01555 / 3.9% / 0.7% |
| 25% familiar | Neural | .00152 / 4.3% / 0.7% | .00064 / 20.8% / 1.1% | .02171 / 55.8% / 9.5% | .01919 / 36.9% / 6.4% |
| 25% varied | PCA | .00533 / 24.2% / 0.7% | .00536 / 70.5% / 1.2% | .00442 / 71.4% / 1.1% | .00439 / 73.3% / 1.0% |
| 25% varied | Neural | .00221 / 4.7% / 0.7% | .00320 / 22.7% / 1.0% | .00339 / 27.0% / 1.9% | .00276 / 30.0% / 1.8% |

The familiar calibration improves neural reconstruction on familiar material in all five paired runs. On novel material it worsens in two runs. Broader calibration improves average reconstruction on novel and randomized material, at a cost on the familiar material. The best mean squared error on a given test often fails to identify the model with the fewest missed approaches. The PCA control trained on synthetic scenes retains the chosen motion threshold remarkably well. We keep raw and linear controls available for downstream studies.

These are repeated fits to a fixed dataset and evaluation population. Material interventions share one motion law and density. A different approach threshold, another world seed or a different motor strategy could change the ranking. These results do not quantify how much information a policy could recover directly from the code using a different decoder.

## Reproduce

From the repository root with the [framework installed](../FRAMEWORK.md), run the following commands.

```bash
node tools/sensory-data.cjs
python -m alife.retina --device cuda
python -m alife.experiments.perception --worlds 64 --steps 128
python -m alife.experiments.calibration --device cuda
python -m unittest tests.test_retina
```

The first command generates a 13,824,000-byte little-endian float32 array at `runs/rays.bin` on the tested machines. Its SHA-256 digest is `cd527dfab9add4ca6849e2f1f2f9d7399d7055bd34beb3a6179a98b57e0be6a0`. The training command uses seed 859 and writes to `runs/retina/`. It reproduced the bundled weights on CUDA with Torch 2.7.1. The transfer evaluation uses those bundled weights even if training is skipped. The CPU is sufficient for every step, with possible numerical differences between training devices. The second evaluation uses the GPU for training and CPU for the common receptor fields and scoring.

The [JavaScript adapter](../adapters/panorama.cjs) and [Torch sensor](../alife/retina.py) agree in a bounded scene with stationary and moving surfaces, occlusion, rotation, contact and empty space. The portability test also checks the learned code projected onto world directions. Exact tangencies can differ with floating point precision. The JavaScript test covers the bounded reference instrument only.

[Original training errors](../results/retina.json) · [Paired worlds and errors](../results/perception.json) · [Calibration counts and seed-level results](../results/calibration.json)

---

**Related experiment** · [Is that shape coming toward me?](looming.md)
