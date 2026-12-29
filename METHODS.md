# One bite later

[Watch the encounter](https://26medias.github.io/artificial-life/conditioning.html) · [Early experiments](PROTOTYPES.md) · [Glossary](GLOSSARY.md) · [What happens if danger changes?](REVERSAL.md)

There’s a meal nearby and a visitor closing in. It can be blue or coral. For this animal’s entire life, just one of those colors can hurt it. The animal has no way to know which one until it gets bitten.

**Does the first bite help it escape the next one?** We give a trained creature a personal record of the color that hurt it. We can turn off its ability to read that record and replay the approach. The visitor’s pursuit and the rule for writing a memory are programmed. The network learned how to move.

This report documents the early conditioning prototype. Later experiments ask a harder question. Can an animal learn to dodge when it has to [work out motion from images](research/escape.md)? [Pip](POND.md) uses another brain trained to weigh hunger against injury.

## Follow the chase

In the [browser example](https://26medias.github.io/artificial-life/conditioning.html), watch **Clover** leave the food just before the visitor would have reached it. Try **Block recall**. Now try speeding up the visitor. Both changes lead to a bite, for different reasons. With recall blocked, Clover stays by the fruit. With the faster visitor, Clover turns and still gets caught.

We hold the picture at the first touch so you can see what happened. The [brain inspector](https://26medias.github.io/artificial-life/conditioning.html#measurements) shows the entire 32-step encounter, including movement after the touch. The example uses one particular trained brain (cost 4, seed 2). Pick seed 1 from the first row to see a brain that often leaves before it has ever been bitten.

## Task

The simulator runs independent 2D worlds in a PyTorch batch. A life starts with a randomly chosen dangerous color (coral or blue, coded ±1). Either color uses exactly the same pursuit rule. Only contact with the dangerous color produces an injury. The environment checks the hidden assignment after movement. No sensory channel contains that assignment.

A trial lasts 32 steps. The forager starts at the origin. A food patch and a visitor start at independent random angles and radii of 0.16–0.32 and 0.85–1.10 respectively. The visitor closes on the forager's previous position at a constant speed sampled from 0.042–0.060 units/step. In varied-speed training, an independent uniform multiplier from 1 to 1.5 is applied once per trial. The camera and pond decorations have no physical effect.

The policy emits a two-component command in the local basis pointing toward the visitor and perpendicular to it. The command is projected into the unit disk. Each update retains 35% of the previous velocity and adds 65% of the commanded velocity, with a top speed of 0.078. The visitor can exceed that speed in the fast condition. The test therefore mixes limitations of the controller and the body.

An approach closer than 0.115 after movement can produce one injury per trial. Reward per step is

```text
food   = exp(−24 × squared distance to food)
effort = squared norm of the projected motor command
reward = 0.065 × food − 0.016 × effort − injury cost × first injury
```

A bite writes the decoded color to an individual memory slot and triggers pain. Energy starts at 1, changes by 0.02 × food − 0.012 × effort − 0.25 × first injury and stays within [0, 1]. The memory key survives the trial. Energy, latent state, sensory history, hormones and pain reset.

## Information flow

| Module | Inputs and outputs | Source of behavior |
|---|---|---|
| [Sensors](alife/world.py) | Relative range and closing speed, pigmentation, two food-offset components, two velocity components and three derived features | Analytic, rotation-equivariant coordinate system |
| [Autoencoder](alife/model.py) | 10 → 32 → 8 → 32 → 10 | Trained to reconstruct synthetic observations |
| Memory | Decoded pigmentation → one stored scalar on injury | Fixed similarity kernel, exp(−2 × squared mismatch), zero when empty |
| Endocrine network | Three 8D codes, recall and pain → 32 hidden units → two sigmoid outputs | Supervised teaching prior, independent of the PPO optimizer |
| Affect | Food − stress − pain, alarm, energy × (1 − stress), 4 × recall × (1 − recall) | Explicit proxies for valence, arousal, control and uncertainty |
| Latent state | First four endocrine hidden activations | Exponentially smoothed with 65% retention |
| Movement | Six decoded motion/food features and eight affect/latent values → 48 → 2 | Gaussian PPO actor during training, mean action during evaluation |
| Value | Same 14 inputs → 64 → 1 | PPO critic used only in training |

The first sensory code pads the initial history. The gland sees the current and two preceding codes. Let d be range clipped to 2 minus 1 and c be eight times closing speed. For synthetic pretraining, the teaching prior for acute release is the larger of pain and recall × sigmoid(5 × (0.25 − d + 0.35 × c)). Sustained release targets the larger of pain and recall. Prior frames in pretraining extrapolate range at constant closing speed. This setup supplies a strong prior that a remembered cue should affect secretion. It leaves the mapping from sensory and internal signals to movement open.

For secretion outputs a and b, the state updates are

```text
alarm'  = 1 − (1 − 0.80 × alarm)  × (1 − a)
stress' = 1 − (1 − 0.95 × stress) × (1 − 0.2 × b)
```

Alarm and stress are names for signals in this model. We have no evidence that the animal feels them. The genome holds speed, metabolism and alarm retention fixed across this experiment. Later work separately studies [inherited differences](research/inheritance.md), [changes to neural weights within one life](research/motor-learning.md) and [larger memories](research/retention.md).

## Training

The [trainer](alife/train.py) pretrains the autoencoder and endocrine network for 1,000 updates on batches of 2,048 synthetic observations with Adam at 0.006. The encoder receives only the reconstruction gradient. These networks are frozen for PPO. For training efficiency, 80% of training worlds start with a simulated prior injury memory keyed to the dangerous color. The others begin empty. Visitors are sampled independently of the dangerous color. Test lives always start empty.

Each training run uses 180 PPO updates × 1,024 simultaneous worlds × 32 steps, or **5,898,240 transitions**. Each update uses four epochs of four shuffled minibatches. Discount 0.98, GAE λ 0.94, clip 0.2, value weight 0.5, log-standard-deviation bonus 0.002 averaged over action dimensions, Adam learning rate 0.002 and gradient norm cap 0.5. The Gaussian log probability uses the raw action before the environment projects it. Both action axes start at log standard deviation −0.6.

The three conditions each use seeds 1 through 5 and the final checkpoint. The conditions were explored sequentially after seeing baseline behavior. Pilot runs used an earlier latent readout and are excluded from this fixed-architecture comparison. This is an exploratory study with five independent training seeds per group. The thousands of evaluation lives measure within-policy variation.

## Evaluation

[Evaluation code](alife/evaluate.py) uses deterministic mean actions on CPU, seed 991 for initial lives and 992 for matched tests. Each run evaluates 4,096 lives. First, the dangerous visitor approaches a naive forager. Every subsequent test copies the resulting memory, even if empty. The second encounter has fresh geometry. Geometry and the base pursuit speed are shared across counterfactual tests. No test writes back to another branch.

| Column | Measure |
|---|---|
| First bite | Fraction injured by the dangerous visitor in the initial encounter |
| Test bite | Fraction injured in a fresh encounter with the same dangerous color |
| No recall | Test bite rate with memory retrieval set to zero, including after contact |
| No hormones | Test bite rate with both secretion outputs clamped to zero. The latent and uncertainty paths are available. |
| Fast test | Intact test bite rate with base visitor speed multiplied by 1.5 |
| Safe food | Average food signal across all 32 steps with the other, harmless color, expressed as percent of maximum |

Two additional controls in the JSON data isolate retrieval through the hormones (recall removed from the latent and uncertainty channels) and reverse the sign of the queried color. In the latter case, baseline seed 2's safe food intake fell from 93.7% to 52.4%. Interventions can create internal states outside the training distribution. They measure reliance on pathways in these weights, without proving a simpler controller could not solve the task.

The browser demonstrates a **fixed geometry replay** across encounters so trajectories are easy to compare. Only the test branches respond to the intervention and speed controls. It uses the same equations as the benchmark. JavaScript uses double precision and PyTorch uses single precision. The [parity test](tests/test_brain.py) checks seven example trajectories step by step.

## Files and regeneration

- Each file in [results](results/) contains the raw run metrics for all five seeds. Rates ending in `_pct` range from 0 to 100. Food and effort are fractions in [0, 1].
- [docs/weights.js](docs/weights.js) contains the 15 inference networks. The export omits the critic and action noise. The Python evaluator reads JSON from that file without executing JavaScript.
- Training and CPU evaluation used Python 3.12 and PyTorch 2.7.1, with CUDA 12.6 for training on an RTX 3080. Re-training on different devices may lead to different strategies.

To replace the published bundle with a new local sweep, run the following **after** training all conditions. This rewrites the tracked results, figure and browser assets. Review the new numbers and update the interpretation before publishing.

```bash
for g in cost4 cost2 varied; do cp "runs/$g/evaluation.json" "results/$g.json"; done
python -m alife.export
python -m alife.report
python -m unittest discover -v
```
