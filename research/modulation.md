# After an unexpected injury, should older evidence still count?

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
