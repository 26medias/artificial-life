# After an unexpected injury, should older evidence still count?

[Artificial Life](../README.md) · [Study 08 in the research log](README.md#08--when-should-a-creature-stop-trusting-old-memories) · [Glossary of brains and memory](../GLOSSARY.md#brains-and-memory)

> One bad meal might be an exception. It might also mean that the whole food supply has changed. Here a small network inside the animal can turn down the influence of older encounters after a surprise.

[Design](modulation-design.md) · [Weights and learning curves](../results/modulation/policies/) · [Evaluation](../results/modulation/summary.json) · [Regulator](../alife/neural/modulation.py)

**After seven benefits, an unexpected injury caused a learned controller to multiply older memory weights by 0.028. An unexpected benefit after seven injuries left them at 0.998.** No training target specified that asymmetry. It helped when many consequences changed together. If just two materials switched, preserving more evidence worked better.

![Retention and action outcomes around a synchronized reversal, plus a paired outcome probe](../results/modulation/modulation.png)

## What is designed and what is learned?

An [earlier experiment](retention.md) established a cost of long-lasting obsolete memories. Here we provide a specific pathway for private physiology to affect memory retrieval. The original 6,725 weights are frozen. Its working memory, online plastic matrix and four pre-existing regulatory signals still operate. The association store has 80 entries, similarity scale 32 and a write match threshold of 0.90.

A new network sees the previous chosen sensory embedding, its forecast, the sensed outcome and prediction error. Three such frames and the previous two internal levels enter a 16-unit tanh layer with two sigmoid outputs. Every individual has independent history and levels. A learned projection of those levels followed by a sigmoid determines a **retention multiplier**. Before writing the latest experience at full strength, all older entries' strengths are multiplied by this value. The result weights their influence during retrieval. Old keys remain available for write matching.

- **Immediate** sets both levels directly to current neural outputs. The network still has history and recurrent feedback from the last levels.
- **Leaky** retains 58% and 96% of the previous levels respectively, followed by saturating uptake at rates 0.63 and 0.19, with cross-inhibition of 0.45. These are the [specified reservoir dynamics](../alife/neural/regulation.py).

The two variants add 949 trainable parameters each and have 5,705 bytes of private tensor state per individual. Both initialize the readout weights at +4 and −4 and bias at 3. The rest of the added networks share an initialization within each pair. Output levels have no semantic labels. Interpreting them as specific feelings would go beyond this test.

Each fit runs 500 actor-critic updates on 384 lives of 48 decisions, using Adam at 0.006, gradient norm limit 1, sampled outcome prediction loss weight 0.4 and the [original loss settings](adaptation.md) without a new secretion target. The critic weights stay fixed. Its loss can still influence the new pathway through the inputs to its frozen computation. The world has 16 randomly signed materials, with exactly half beneficial, and three visible sites. In 75% of lives every assignment reverses at a uniformly sampled index from 9 to 39. There is no advance notice. The mechanism only receives the outcome after each decision.

## What changed in unseen lives?

Mean signed benefit per decision across five trained pairs and 2,048 common worlds per fit. Full strength keeps the 80-entry store at multiplier 1. The fixed-rate control maximizes performance on separate calibration worlds drawn from the training distribution. All five selected 0.90 from nine candidates. The last two columns replay a different individual's sequence of multipliers at the same times, leaving the recipient's own observations, actions and outcomes in place.

| World | Full | Fixed | Immediate | Leaky | Replay immediate | Replay leaky |
|---|---:|---:|---:|---:|---:|---:|
| Training distribution, fresh worlds | .4184 | .4516 | .5047 | .4616 | .4202 | .4410 |
| Stable | .7119 | .6604 | .7068 | .7020 | .7070 | .7024 |
| All effects reverse | .4844 | .5517 | .6046 | .5670 | .6045 | .5693 |
| One pair swaps | .6807 | .6448 | .6516 | .6752 | .6534 | .6757 |
| Independent reassignment | .5902 | .6007 | .6198 | .6142 | .6184 | .6144 |
| Six materials, all reverse | .7308 | .7883 | .8081 | .7867 | .8083 | .7862 |
| 32 materials, all reverse | .3056 | .3773 | .4376 | .3949 | .4381 | .3978 |
| Stable, high sensory noise | .3564 | .2514 | .3087 | .2719 | .3097 | .2736 |
| Appearance scrambled | .0020 | .0026 | .0033 | .0028 | .0043 | .0027 |

The first row is the primary comparison. The immediate model beat the calibrated constant in every pair by .0498 to .0552. The leaky model beat the same constant by .0034 to .0131 and trailed the immediate model by .0368 to .0518. The leaky model did better than immediate when only one pair swapped. Neither learned intervention improved on keeping full strength in stable conditions, under high noise or when one pair swapped. The comparison to a 16-entry updating store and the original short queue is also included in the evaluation records.

### Is the personal timing important?

Self replay reproduced every action. Switching to a different life's sequence cost the immediate model .0844 on the training distribution, ranging from .0818 to .0862 across fits. For leaky signaling the loss averaged .0205. In the longer synchronized reversal, another organism's sequence worked almost equally well. The longer tests have 96 steps and all switches occur at index 48. If the change is shared, a peer's internal reaction can reveal useful timing information. This replay is a researcher intervention. The organisms do not actually communicate.

At the first changed contact the immediate model received mean net benefit −.798 while its retention multiplier was still .997. On the **next** tick the multiplier fell to .231. The leaky model's first post-feedback multiplier was .822. Its mean benefit across the first eight changed decisions was −.258 versus −.001 for the immediate model.

### Does the response depend on injury or violated expectation?

Force contact with one material eight times. After the first seven outcomes agree, branch only the eighth feedback. Record the first multiplier after it arrives. All sensory measurements and preceding decisions match between these two branches.

| Previous effect | Mean predicted benefit | Immediate, repeat | Immediate, reversed | Leaky, repeat | Leaky, reversed |
|---|---:|---:|---:|---:|---:|
| Benefit | .896 | .998 | .028 | .979 | .860 |
| Injury | .143 | .998 | .998 | .974 | .977 |

Only injury following benefit produced a large immediate drop. One possible explanation is that the original policy rarely chooses sites it already expects to hurt. The response may also exploit the artificial assumption that most training changes affect everything simultaneously. We did not prescribe the asymmetry, but the only mechanism the new pathway can use is global weakening of older records. The experiment provides evidence of learned regulation in a setting built to make it useful. The earlier near-null effect of the original hormone intervention still stands.

## Reproduction

Use [the framework setup](../FRAMEWORK.md). The archive includes every new network's parameters and training curve. Loading one requires the matching [frozen base weights](../results/adaptation/policies/). Calibration seed 280189 and evaluation seed 312397 differ from the training seeds. The first four cases for fit 401 matched a CPU rerun to within 0.000001 in mean scores and contrasts. For a quick re-evaluation from the archive, use the first command below.

```bash
python -m alife.experiments.evaluate_modulation --root results/modulation/policies --worlds 64 --seeds 401 --cases training reverse
python -m unittest tests.test_modulation
python -m tools.audit_modulation
python -m alife.experiments.modulation --device cuda --graph
python -m alife.experiments.evaluate_modulation --device cuda
python -m pip install -r requirements-figures.txt
MPLBACKEND=Agg python tools/plot_modulation.py
```

## Longer training and learned kinetics

[Extended fits](../results/modulation/extended/policies/) · [Evaluation with fresh seeds](../results/modulation/extended/summary.json) · [Follow-up design](modulation-design.md#follow-up-after-the-500-update-results)

We repeated the direct and leaky fits for 2,000 updates each. Their net benefit matched every logged point of the original first 500 updates exactly. A third condition used 953 trainable parameters. The four additions are two learned retention rates and two learned uptake rates, each bounded by a sigmoid and initialized at the original kinetics. The saturation law and inhibition are held fixed. The 6,725 shared base weights remain frozen. Calibration seed 405081 and evaluation seed 409177 give 2,048 fresh worlds per case. All five fits selected constant decay 0.90.

| Test | Full strength | Calibrated fixed | Immediate | Fixed kinetics | Learned kinetics |
|---|---:|---:|---:|---:|---:|
| Training distribution | .4156 | .4510 | .5039 | .4889 | .5076 |
| Stable | .7098 | .6587 | .7032 | .7053 | .7024 |
| Synchronized reversal | .4835 | .5488 | .6051 | .5901 | .6057 |
| Asynchronous reversal | .4980 | .5505 | .6088 | .5950 | .6097 |
| One pair swaps | .6778 | .6424 | .6441 | .6649 | .6424 |
| New assignments | .5887 | .5996 | .6166 | .6134 | .6176 |
| Six materials, reversal | .7284 | .7891 | .8094 | .7960 | .8098 |
| 32 materials, reversal | .3059 | .3787 | .4409 | .4305 | .4372 |
| High noise | .3571 | .2502 | .3040 | .2986 | .2902 |
| Scrambled | −.0017 | −.0012 | −.0006 | −.0007 | −.0013 |

After longer training the fixed-kinetics gap against immediate signaling was .0150 on the training distribution, down from .0431 in the first study on different test worlds. Learned kinetics gained .0037 on average over immediate signaling, ranging from .0012 to .0071 over the five paired fits. This small advantage did not extend consistently to the other tasks. The ability to keep all old associations was useful when the materials stayed stable.

![The learned controller weakens older associations when an injury violates a strong forecast, and personal timing matters most with asynchronous changes](../results/modulation/extended/timing.png)

### Separate the injury from the forecast

Keep the seven-benefit history and eighth injury, then replace the **internal forecast** just before the injury signal is processed. Set the two forecast channels to *p* and 1 − *p*. Prediction error is recomputed from the replacement. With learned kinetics, the mean memory multiplier is .9992 at *p* = .5, .8521 at *p* = .8, and .0006 at *p* = 1. The injury is physically identical throughout. Repeating with a beneficial outcome leaves the multiplier near .9992. The response therefore depends on both forecast and feedback. The manipulation does not separate direct use of the forecast from use of its prediction error.

### Isolate synchronization

In both 96-step cases every world reverses exactly once. The change occurs at index 48 in one case and is sampled uniformly from indices 16 through 80 in the other. The immediate and learned-kinetics controllers lose .0007 and .0003 respectively when given another world's multiplier at a synchronized reversal. With asynchronous reversals those losses rise to **.1014 and .1010**. Fixed kinetics shows losses of −.0004 and .0745. Timing can make signals interchangeable across individuals in a synchronized experiment, even when private feedback is useful elsewhere.

### Which level matters?

Mean fitted retention was .0175 for level one and .8805 for level two. Mean uptake was .9786 and .9496 respectively. The original readout weights start at +4 and −4 and the pools start with different rates. These labels and initial asymmetries may bias which level becomes fast. A learned time constant tells us how a signal could behave. Its actual use also depends on the incoming drive and on the readout.

On [another set of worlds](../results/modulation/extended/channels.json), we copied one pool's trajectory from a different individual after the kinetic update but before reading out retention. The imposed concentration also entered the recipient's next recurrent update. Replaying both personal levels reproduced each decision. Replaying both donor levels reproduced all actions of the donor-multiplier intervention. The table gives **loss in net benefit per decision** against unaltered behavior. A negative number indicates an improvement from substitution.

| Controller | Test | Substitute first | Substitute second | Substitute both |
|---|---|---:|---:|---:|
| Learned kinetics | Training distribution | .0708 | .0328 | .0921 |
| Learned kinetics | Asynchronous reversal | .0794 | .0256 | .1027 |
| Learned kinetics | Stable | −.0076 | −.0073 | −.0001 |
| Learned kinetics | One pair swaps | −.0270 | −.0331 | −.0005 |
| Fixed kinetics | Training distribution | .0557 | .0075 | .0675 |
| Immediate | Training distribution | .0567 | .0450 | .0902 |

Both fitted channels contribute when the whole environment may change, with a larger loss from interrupting the fast channel. In the sparse change case, interrupting one channel improved performance while replacing both had little effect. The two levels interact. A substitution can create combinations of concentrations that the original regulator would rarely produce. The individual losses cannot be added or treated as independent percentages of responsibility.

```bash
python -m alife.experiments.modulation --device cuda --graph --batches 2000 --kinds direct leaky fitted --out runs/modulation-long
python -m alife.experiments.evaluate_modulation --extended --device cuda --root runs/modulation-long --out runs/modulation-long.json
python -m alife.experiments.level_control --device cuda
python -m tools.audit_modulation results/modulation/extended --earlier results/modulation/policies
MPLBACKEND=Agg python tools/plot_levels.py
```

---

**Related experiment** · [When should an animal let go of a memory?](revision.md)
