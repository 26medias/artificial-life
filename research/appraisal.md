# What does an internal concentration predict?

[Artificial Life](../README.md) · [Study 20 in the research log](README.md#20--can-an-internal-signal-warn-of-an-injury) · [Glossary of brains and memory](../GLOSSARY.md#brains-and-memory)

> A terrible meal might change how an animal treats a food it has never met. We give two internal signals separate jobs, predicting help and predicting harm. Then we ask how much the animal’s next choice depends on those predictions.

After a single injury, a trained organism was much less likely to open its intake at a **new** surface. Exchanging just two internal concentrations with those of an individual that experienced benefit reversed this response. After 16 intervening refusals almost all of the difference for a new surface had disappeared. The difference for a repeat of the original surface was still 98 percentage points.

Training one concentration to predict benefit and the other to predict injury made them easier to read directly. It produced little measurable change in the value of the organism's choices. With a separate fitted readout, the two unconstrained signals predicted about as well.

![Return, prediction errors and a paired intervention on the two signals](../results/appraisal/signals.png)

[Fixed protocol](appraisal-design.md) · [Controller](../alife/neural/appraisal.py) · [Reference observer](../alife/analysis/anticipation.py) · [All results and paired estimates](../results/appraisal/evaluation/summary.json)

## What reaches the organism

A body senses a small array of surfaces. It can open at one site or decline. Opening reveals a gain or an injury. Without contact, neither the body nor its training loss gets the outcome. The balance of good and harmful new materials drifts between two hidden regimes. A surface that persists keeps its effect. Six noisy channels can identify an individual material, but the appearance of a new material is independent of its effect.

A shared encoder compresses the sensory reading at each site and a decoder learns to reconstruct it. Four private records associate sensory embeddings with the effects of previous contacts. A neural regulator uses recent frames to drive two bounded concentrations, which normally have passive retention, saturation and mutual inhibition. An intake head uses the current embedding, retrieved evidence and both concentrations. The weights were trained offline with reinforcement learning. Each new individual starts with fresh internal state. It acquires associations and changes state during its own life. There is no inheritance or change to the network weights during these tests.

We compared five controllers with eight matched initializations each. **Latent** concentrations had no prescribed meaning. **Grounded** training penalized differences between concentrations before acting and the next observed contact outcome. **Decoded** put the same objective on a learned transformation of the concentrations. **Immediate** replaced passive retention with the current drive, retaining neural access to recent frames and previous concentrations. **Fixed** always received two values of .5 and retained the associative store.

## Direct prediction improved in eight of eight fits

The reference test presents a single fresh material on every tick. An observer that knows the transition rates can calculate the probability of injury from the same contact history. We forced sampling independently of the agent on two thirds of ticks. We measured both channels against the observer before every decision, including refusals. This avoids judging prediction only where a particular organism chose to open.

The table gives mean root mean square error on 2,048 held-out histories. The column for ordering lets each fit choose which channel means benefit. The fitted readout uses an affine map with clipped predictions. Both diagnostics use 512 separate histories. The last two columns give net benefit per decision during **voluntary** sampling on different lives.

| Controller | Direct error | Best order | Fitted readout | Usual two sites | One new site |
|---|---:|---:|---:|---:|---:|
| Latent | .2616 | .2073 | .0456 | .2220 | .1486 |
| Grounded | .0939 | .0939 | .0457 | .2223 | .1496 |
| Decoded | .2922 | .2374 | .0438 | .2210 | .1476 |
| Immediate | .3419 | .2963 | .0387 | .2220 | .1490 |
| Fixed | .2155 | .2155 | .2155 | .1648 | .1075 |

The decoded controller's own trained readout scored .0741. The direct predictions of the grounded controller still have substantial error. Its training examples include lingering surfaces, a choice between sites and selective feedback. The reference uses an entirely fresh single site and forced sampling. Neither the posterior probabilities nor the hidden regimes reached any network in training.

For the two primary estimates, each row below is grounded minus latent at the same training seed. A negative error difference favors grounding. The descriptive 95% intervals resample the eight training pairs 32,768 times. Test worlds are shared across fits.

| Seed | Usual net benefit | Direct error |
|---|---:|---:|
| 108007 | −.00200 | −.03092 |
| 108011 | −.00008 | −.03712 |
| 108029 | −.00496 | −.03195 |
| 108047 | +.00063 | −.39427 |
| 108061 | +.00356 | −.27600 |
| 108079 | +.00383 | −.28028 |
| 108089 | +.00320 | −.24903 |
| 108107 | −.00192 | −.04235 |
| Mean | +.00028 | −.16774 |
| Interval | [−.00179, +.00226] | [−.26211, −.06804] |

Even allowing a channel reversal left a difference of −.1134 [−.1899, −.0586]. Fitting the readout reduced it to +.00007 [−.00298, +.00256]. An internal state can carry information about future events in coordinates we would have difficulty interpreting by eye.

## Was the information useful?

A 32-step decision problem on the fresh stream lets us compare the organism to a planning observer. Backward induction on a grid of 32,768 belief intervals gives an estimated optimal value of .1612 units per decision. A sample can have negative immediate value and still be worth taking for what it reveals. In those situations the grounded controller opened 66.1% of the time. When the immediate expected benefit was positive it opened 99.7% of the time. This behavior is consistent with sampling to learn. Other stochastic policies can also produce it.

The observer also estimates the expected value lost by the current choice on the histories an individual actually encountered, assuming optimal decisions thereafter. This averaged .0098 for grounded, .0102 for latent and .0532 for fixed. These are conditional expectations. Realized returns in finite samples need not differ from the optimum by exactly those amounts.

| Intervention on grounded controller | Usual two sites | One new site |
|---|---:|---:|
| Ordinary | .2223 | .1496 |
| Block retrieval | .1448 | .1488 |
| Hold both concentrations at .5 | .1395 | .0059 |

When the hidden state was independent across ticks, the grounded controller earned −.0001 on the fresh stream. In the usual two-site setting it could still earn .1509 because old materials could recur. If both materials stayed permanently it earned .5602. With four sites and the usual persistence it earned .2195.

## Exchange a private state between two lives

Force a single contact in otherwise identical lives. Give one organism benefit and the other injury. After zero or more forced refusals, show either a new image or an exact repeat. The next table gives the **difference in probability of opening after benefit minus after injury** in 1,024 pairs per fit. The only intervention at the measured decision is the one named in the first column.

| Decision immediately after contact | New image | Exact repeat |
|---|---:|---:|
| Ordinary | +.677 | +1.000 |
| Swap benefit concentration | −.012 | +.944 |
| Swap injury concentration | +.015 | +.978 |
| Swap both | −.670 | +.195 |
| Block retrieval | +.674 | +.676 |

On an unfamiliar image, the ordinary probabilities were .9998 and .3225. With zero, one, two, four, eight and sixteen refusals between exposures the ordinary difference was .677, .695, .576, .285, .093 and .018. It initially increased despite passive decay. The regulator can keep secreting. At the final delay the difference on the familiar image was .983.

Swapping both concentrations can create a conflict between a general expectation and an intact record of an individual material. Single-channel interventions need not add. These tests show a causal contribution to intake decisions in this setting. They do not establish that the concentrations are universally calibrated or that these organisms experience a subjective emotion.

One result complicates a simple division of labor. Even with the two signals fixed, an individual opened .518 more often after benefit than injury on unfamiliar images. Blocking recall removed the entire difference. The [memory exchange experiment](addressing.md) asks how a memory for particular encounters could achieve that.

## Reproduce

The [40 final controllers](../results/appraisal/policies/) and [measurements](../results/appraisal/evaluation/) include all eight paired fits, rounded diagnostic readings, individual outcome counts and block averages for the paired probes. The first command recalculates the reported statistics on CPU. The remaining commands redraw the figure, evaluate saved weights or repeat training.

```bash
python -m alife.experiments.evaluate_appraisal --out results/appraisal/evaluation --audit
python -m pip install -r requirements-figures.txt
python -m tools.plot_appraisal
python -m alife.experiments.evaluate_appraisal --root results/appraisal/policies --device cuda
python -m alife.experiments.appraisal --device cuda --graph --resume
```

The archived evaluations used PyTorch 2.7.1 with CUDA. The training budget was 1,000 updates of 384 parallel lives of 32 decisions for each fit. Omit `--graph` and use `--device cpu` to run without CUDA. Device changes can alter sampled trajectories.

---

**Related experiment** · [What does the organism expect from a new material?](priors.md)
