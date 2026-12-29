# Private learning under changing consequences

[Artificial Life](../README.md) · [Study 03 in the research log](README.md#03--can-a-private-experience-change-a-later-choice) · [Glossary of brains and memory](../GLOSSARY.md#brains-and-memory)

> Each simulated animal has a choice of things to taste. Appearance gives it a way to recognize a material, but only a taste reveals the consequences. This strips away the problem of moving so we can study what a single life teaches the brain.

## Question and design

Can a controller learn from the consequences of its actions in a single life, then revise its behavior when the same materials have different effects? Which private mechanisms does that behavior actually depend on? Does a modular design outperform a recurrent alternative with a similar number of trainable parameters?

This is a small identification experiment. It removes navigation and social interference so that changing behavior has a tractable interpretation. Each organism samples one of several physical sites per tick. It sees measurements at **all** sites before its choice. Its body reports the benefit and discomfort of the last sample. Neither a material's identity, its effect before sampling, the world clock nor the time of a change is an input. A new population of worlds receives fresh materials and fresh effect assignments. Even perfect memory of previous training worlds is insufficient.

The starting benchmark uses six materials per world, three beneficial and three harmful. At each step three different materials are offered, with a new order, jittered sensory features and no unobserved option to abstain. One sample yields one unit of benefit or injury. Halfway through some lives the assignments reverse. The primary outcome is mean net benefit across unseen lives, normalized per tick. Also compare the first choice, early and late choices, and the immediate cost and subsequent recovery after the switch. A uniform choice has expectation zero. The best available choice can score below one on average when all sites are harmful.

This is a contextual bandit. Its forced sampling and simple consequences are experimental choices. It cannot establish natural fear, avoidance of moving bodies, general intelligence or survival benefits. A later transfer test should restore travel, persistence, competition and a cost of action.

## Mechanisms to compare

- A shared encoder, attention and site-scoring head with a recurrent state. Attention occurs after measuring all sites.
- A modular controller that also writes individual episodes, changes a private matrix of associations and uses neural secretion driven by a short sensory history. Separate kinetics govern how the concentrations accumulate, interact and decay. An auxiliary loss links two secretions to sensed benefit and discomfort. Other dimensions have no fixed interpretation.
- A modular variant with the same parameterization and no assignment of emotional meaning to any secretion.

Every policy learns from signed consequences, with an auxiliary prediction of the sample's bodily effects. The auxiliary prediction is fitted only on sites the policy actually samples. No oracle loss on alternative actions is allowed. The baseline and modular designs get the same numbers of training lives and decisions. We will report the size and cost of the private state separately from the number of trainable parameters.

## Checks before interpretation

1. Compare the first action with chance. Shuffle feedback between worlds, reset all private state between decisions and remove correspondence between appearance and effect.
2. Measure trained policies on fresh seeds in the training regime, on longer lives with no switch, under a new mapping rather than a reversal and with different numbers of sites or materials.
3. Block episodic recall, private association updates, endocrine signaling and recurrent state separately. These are acute interventions in a trained network. Compensation by other pathways or changes to the distribution of internal activations can complicate causal interpretations.
4. Report the distribution across separately trained models. Many evaluations of a single policy do not establish stability across training initializations.
5. Preserve a replayable trajectory and check the optimized training path against the engine's sense → act → resolve loop.

## Context

The distinction between the outer training procedure and the learning dynamics of a recurrent policy follows [Wang et al. on deep meta-RL](https://arxiv.org/abs/1611.05763). The private state comparison is motivated by [Miconi et al. on differentiable plasticity](https://proceedings.mlr.press/v80/miconi18a.html) and [Ritter et al. on episodic recall](https://arxiv.org/abs/1805.09692). The implementations and experimental questions here are our own. These studies motivate the mechanisms and provide no evidence for the performance of this implementation.

## Evaluation protocol

The reference suite uses 2,048 common test worlds. Each learned policy samples its actions with the same random draws. The primary comparison uses the training distribution with fresh signatures, noise, offers and change times. Hold the interval to exactly 24 decisions before and after a switch to measure the recovery curve. Include a random redraw of assignments, a 96-tick stationary life, 12 materials, six available sites and higher sensor noise. In a negative control we reassign the displayed signatures independently of each set of consequences.

In a separate paired probe, present a material, force contact, then offer that material again. Compare the probability of choosing it after receiving either benefit or injury from the same contact. The same prior history, measurements and unchosen alternatives occur in both branches. Repeat after inserting 4, 16 and 64 forced contacts with unrelated materials and identical feedback across branches. The probability contrast isolates the effect of the initial experience. This probe is a memory test outside the training distribution. Relate the first two secretion channels to input feedback at an update tick. The hybrid loss explicitly encourages that relationship. Compare the unanchored policy and separately measure the effect of blocking regulation on return.

## Follow-up on the comparison budget

The first parameter-matched evaluation favored the modular designs. These models have 870 bytes of explicit state per life, compared with 161 for the reference GRU policy. To investigate that asymmetry, fit two additional controls. Widen the GRU to 204 units for 873 bytes of private state and keep the same 600 batches. Separately train the original recurrent policy for four times the experience (2,400 batches). Keep the initialization seeds, Adam settings, forecast objective and evaluation suite fixed. The wide control has many more trainable parameters. The extended control gets many more interactions. These are sensitivity checks for distinct resource limits. Neither is a new primary comparison or an optimization of the recurrent architecture.

## Results on 15 trained policies

![Policy response to reversal and memory retention across intervening contacts](../results/adaptation/learning.png)

Mean net benefit is in [−1, 1]. A score of 0.591 corresponds to 79.5% beneficial samples. The oracle for the primary evaluation achieved 0.901. The same 2,048 evaluation worlds are paired across models. Reported variability is across the five independent training seeds. The lines for the two modular conditions nearly coincide.

| Evaluation | Hybrid | Latent | Recurrent |
|---|---:|---:|---:|
| Primary, mean ± training SD | 0.5907 ± 0.0013 | 0.5909 ± 0.0008 | 0.4782 ± 0.0166 |
| Fixed reversal at step 25 | 0.6095 | 0.6095 | 0.5054 |
| New assignment at step 25 | 0.6574 | 0.6573 | 0.5130 |
| 96 decisions, no change | 0.7489 | 0.7497 | 0.5609 |
| 12 materials | 0.3550 | 0.3552 | 0.2406 |
| Six available sites | 0.8658 | 0.8653 | 0.8136 |
| Higher sensory noise | 0.4361 | 0.4358 | 0.3379 |
| Signatures scrambled | −0.0062 | −0.0067 | −0.0033 |

All five paired hybrid runs beat the parameter-matched recurrent policy on the primary evaluation. Differences ranged from 0.0919 to 0.1292. Both models retain the previous selected embedding and predicted effect, so the recurrent control is a learned contextual policy with an explicit sensory interface. The acute block of episodic recall reduces the hybrid result by 0.1892. Blocking the private plastic map costs 0.0190. These differences cannot be added as independent explanations. An intervention changes subsequent actions and therefore the evidence the animal receives.

Immediately before the fixed reversal the hybrid earned 0.745 on average over four steps. Its first decision with the new consequences earned −0.732, worse than chance. It averaged 0.647 on decisions 29–32 and 0.726 on the last four. This initial cost is evidence of a carried preference becoming maladaptive. The first choice in a fresh life averaged 0.024 for both modular policies and 0.005 for the recurrent model. Sampling error is appreciable on a single decision across 2,048 worlds. The standard error of a fair ±1 draw over that sample is 0.022.

### What matters within a life?

| Intervention on the trained policy | Hybrid | Latent | Recurrent |
|---|---:|---:|---:|
| Reset all private state every tick | 0.0006 | 0.0012 | −0.0002 |
| Rotate bodily feedback between worlds | 0.0013 | 0.0010 | −0.0024 |
| Block episodic recall | 0.4015 | 0.4057 | — |
| Block the private plastic layer | 0.5717 | 0.5709 | — |
| Suppress regulatory drive and concentrations | 0.5905 | 0.5904 | — |
| Zero recurrent state before each step | 0.5832 | 0.5824 | 0.2579 |
| Block the prediction error input | 0.5909 | 0.5910 | 0.3631 |
| Select the largest logit | 0.6019 | 0.6011 | 0.4839 |

**Interpretable secretion did not produce an observable advantage here.** At a paired contact the hybrid's first two neural outputs averaged [0.980, 0.024] following benefit and [0.028, 0.971] following injury. The auxiliary objective explicitly trains this distinction. The average return difference between hybrid and unanchored policies was −0.00014. Suppressing regulation changed the hybrid return by less than 0.0002 on average. The measurements support an interpretable signal, with little evidence that behavior relies on it in this task. Calling that signal fear would go beyond this evidence.

### What remains after distraction?

The probe reports the probability of choosing the repeated material after a beneficial experience minus that after an otherwise identical injurious experience. A gap of zero means the next decision. Distractors have independent appearances with forced contact. The intervening feedback sequence is identical in both branches.

| Intervening contacts | Hybrid | Latent | Recurrent |
|---:|---:|---:|---:|
| 0 | 0.9812 | 0.9809 | 0.6563 |
| 4 | 0.6417 | 0.6395 | 0.2611 |
| 16 | 0.0168 | 0.0171 | −0.0378 |
| 64 | 0.0008 | 0.0009 | −0.0002 |

The short history is useful. The same design fails to preserve the original preference through many unrelated contacts. The negative 16-contact recurrent result is small and depends on a probe whose forced action sequence differs from ordinary training. The current data do not demonstrate durable long-term knowledge.

## Implementation and training

Each material is a vector of six independently uniform sensor responses in [−1,1], sampled once per life. Gaussian measurement noise has standard deviation 0.09, increased to 0.40 in the noise test. Training uses 32 decisions per life. With probability 0.75, the first 13 to 19 decisions use the original assignment and the remaining decisions use its inverse. Otherwise the mapping is fixed. A new random assignment can preserve some or all earlier effects in the redraw test. No material counts or switch indicators enter the controller.

A shared affine layer and tanh produce 12 features for each sensory site. Attention uses the previous working state and any concentrations. A GRU receives the attended input, the previously sampled representation, a valid-contact flag, the current bodily feedback, its difference from the forecast and any current concentrations. A shared site decoder combines the working state with the local embedding and its elementwise interaction with a query. It scores actions and predicts bodily feedback. A value head reads the state and mean decoded features. Every motor decision samples a categorical distribution except for the greedy control.

The modular variant also uses the following private mechanisms.

- A queue of five previous choices pairs unit-normalized embeddings with sensed effects. Similarity uses an exponential of eight times cosine similarity minus eight, discounted by 0.65 in log weight for every older entry. A null mass of 0.1 competes with these memories. This retrieval scheme is designed.
- A 12 × 2 plastic layer retains 99.5% of its weights per step. Each contact changes the weights by the outer product of the previous key and the residual between its newly observed effect and predicted effect. A learned scalar sigmoid gate controls the size of the change. The predictive update is specified. Which cues become associated and the write gate depend on experience and training.
- A separate network sees three frames of the attention summary, previous embedding and bodily feedback, plus current concentrations. Every two decisions it sets four bounded secretions. The concentrations first decay and then fill a fraction of the remaining capacity. Retention varies linearly from 0.58 to 0.96 and uptake from 0.63 to 0.19. The first two concentrations suppress each other's incoming drive by a divisor of one plus 0.45 times the other concentration. Both architectures with a regulator share these kinetics. In the latent variant all neural outputs lack assigned meanings. Its kinetics are still programmed.

Training uses full-trajectory backpropagation and stochastic actor-critic optimization with [generalized advantage estimates](https://arxiv.org/abs/1506.02438), discount 0.94, trace factor 0.75, squared critic loss weight 0.25 and entropy bonus 0.012. It also fits sampled effect prediction by squared error with weight 0.4. The hybrid adds squared error between two updated secretions and the last sensed bodily effects, weighted by 0.5. No loss supplies the correct action. Adam uses learning rate 0.003 and global gradient norm clipping at 1.0. Each fit uses 600 updates × 384 lives × 32 steps, or 7,372,800 decisions. The five seeds are 401, 409, 419, 421 and 431. Every training seed uses common environments and action sampling quantiles across methods. Evaluation seed 75229 is separate.

| Model | GRU width | Decoder width | Parameters | Private bytes per individual |
|---|---:|---:|---:|---:|
| Hybrid and latent | 20 | 24 | 6,725 | 870 |
| Recurrent | 26 | 22 | 6,718 | 161 |

The budget counts all trainable parameters and the explicit tensor payload of private controller state. It excludes allocation overhead, transient activations, environment state and optimizer storage. The modular advantage is conditional on the coding assumptions, optimizer, experience budget and assay. It cannot be attributed to modularity in the abstract.

## What changes with a larger recurrent model or longer training?

| Controller | Parameters | Private bytes | Decisions per fit | Primary net benefit, mean ± training SD |
|---|---:|---:|---:|---:|
| Recurrent | 6,718 | 161 | 7,372,800 | 0.4782 ± 0.0166 |
| Wide recurrent | 154,924 | 873 | 7,372,800 | 0.5353 ± 0.0152 |
| Longer recurrent training | 6,718 | 161 | 29,491,200 | 0.5411 ± 0.0123 |
| Hybrid | 6,725 | 870 | 7,372,800 | 0.5907 ± 0.0013 |

Both changes narrow the observed gap. Neither closes it under these settings. The first 600 updates of the extended recurrent runs reproduced the primary training curves exactly at all 12 logged checkpoints across five seeds. The controls still score close to zero with scrambled appearance. These comparisons do not establish a compute-optimal design. Memory size, trainable parameter count, architecture and experience are different resources.

[Budget control results](../results/adaptation/limits.json) · [Budget control weights](../results/adaptation/limits/)

## Reproduce

The [15 primary policies](../results/adaptation/policies/) are compressed JSON with the architecture, seed, full training configuration, learning curve and weights. Evaluation works on CPU with the core dependencies. The recorded scores use CUDA, PyTorch 2.7.1 and float32. Re-evaluation on CPU gave a maximum absolute difference below 0.000001 in the 15 models' mean condition scores, controls and paired probability contrasts. Exact checkpoint replay is tested on a single device.

```bash
python -m alife.experiments.evaluate_adaptation --root results/adaptation/policies
python -m examples.experience
python -m unittest tests.test_learning tests.test_evaluation tests.test_trace
```

To train all conditions and repeat the plots, use the following commands. Training can also run on CPU by omitting the CUDA arguments. The graph option captures the fixed trajectory forward and backward operations. Every replay gets fresh environments and action quantiles. A CUDA test compares weights and losses with ordinary eager training.

```bash
python -m alife.experiments.adaptation --device cuda --graph
python -m alife.experiments.evaluate_adaptation --device cuda
python -m alife.experiments.adaptation --device cuda --graph --out runs/limits --methods wide
python -m alife.experiments.adaptation --device cuda --graph --out runs/limits --methods recurrent --batches 2400
python -m alife.experiments.evaluate_adaptation --device cuda --root runs/limits --methods wide recurrent --out runs/limits.json
python -m pip install -r requirements-figures.txt
python tools/plot_adaptation.py runs/learning.json --out runs/learning.png
```

The [evaluation data](../results/adaptation/learning.json) include every seed's learning curve, the effect of each intervention, per-step scores and probe contrasts. Models use the [site controller](../alife/neural/sites.py), [regulation](../alife/neural/regulation.py), [private memory](../alife/neural/memory.py) and [material sampling assay](../alife/habitats/sampling.py). The benchmark's optimized path and the ordinary engine agree on observations, sampled actions, internal signals, outcomes and accumulated balances in the parity test.

---

**Related experiment** · [Is a bigger memory always better?](retention.md)
