# What does an explicit displacement record buy a learner?

[Artificial Life](../README.md) · [Plan 109 in the research log](README.md#109--does-a-navigator-need-help-keeping-track-of-its-steps) · [Glossary of brains and memory](../GLOSSARY.md#brains-and-memory)

> A navigator can add up movements since a meal to estimate where it ate. A neural network might also learn to do that calculation for itself. Here several brains get the same kind of journey and different ways to remember it.

Changing the supply during training improved late feeding with a [structured motion controller](homing-design.md). But we gave it several advantages. It can calibrate each command, integrate measured movement, reset a separate record at each of two types of intake, and compare all available commands to each record with shared weights. Could less specialized networks reach similar performance within the same amount of experience?

This comparison follows the fixed-training results and a first [unrewarded return test](sites-design.md). We have seen those outcomes for the structured controller. Retain those weights. Train all alternatives from scratch and test every method on new worlds. Focus on the plane so all methods have the same four commands. Treat the experiment as a comparison of complete systems under a specified training budget. Similar parameter counts cannot equalize computation, inductive bias or optimization difficulty.

## Four controllers

All have the same frozen chemical encoder for a given seed. Once per movement it compresses twelve local readings into five numbers. The other external inputs are two current reserves, two intake pulses and the measured two-component movement since the last decision. Each body also knows the command it executed last. There are no privileged inputs.

| System | Trainable parameters | What is supplied |
|---|---:|---|
| Structured | 6,774 | The original shared motor scorer, per-command calibration, two displacement records, directional projections and recurrent regulator. |
| Lengths | 6,774 | Identical initial weights and program. Set the two projections onto integrated displacements to zero during training and evaluation. Retain distances, calibration, previous movement and all other signals. Unused projection weights still count. |
| Recurrent | 6,752 | A GRU with 39 hidden units receives the 11 sensory values and a one-hot code for the previous command, all zeros at birth. A linear layer produces four action scores and one value. |
| Feedforward | 6,773 | Two 72-unit layers with tanh activations followed by the same five outputs. It has the same 15 inputs as the GRU and no hidden state between calls. |

The latter two have to learn any useful calibration or integration from experience. They cannot be expected to work unchanged with six commands. The first two share features across the available commands. All sample using one Gumbel perturbation per possible command. No new method receives a special objective for returning to a place.

## Matched learning opportunity

In each of the two [supply conditions](homing-design.md) train on 600 batches of 192 new lives of 192 movements each. The scalar signal is .1 times the lower store. Use the same actor-critic return, learning rate .003, discount .98, trace .95, entropy weight .001, value weight .25, Adam and gradient clipping at norm one. The twelve IDs 227101–227112 fix initial weights **within** an architecture, the sensory encoder and the sequences of training draws across conditions. They cannot imply identical initial behavior across different networks. Record every fit and learning curve. Do not select checkpoints by test outcome.

Inspect 227101 in development. Exclude it from the estimates. With each new alternative check small accelerated batches against ordinary training. We will use the same hyperparameters and final batch for all. If a system performs poorly this comparison alone cannot exclude an optimization failure.

## Tests

For each fit use 96 fresh worlds with seed 730,000 above the fit. Follow the [fixed and repeating evaluation](homing-design.md) for 768 movements from birth on disturbed ground. Use the same worlds, motor wiring, disturbances and random quantiles by time. Require the two supplies to give identical commands until and including the first entry that delivers a meal only on repeating ground. Reconstruct both intake streams in unwrapped coordinates.

The primary measure is mean lower store during movements 385–768, including all starts, **after training and testing on single sources**. Compare structured minus recurrent within fit. Show the two other alternatives and all four training and test supply combinations. Also give the fraction reaching both supplies and the fraction of late steps with two positive stores. Include random commands as a reference.

On the plane also run the two-site test on 512 new situations per fit with seeds 740,000 above the fit for opposite sites and 741,000 above for diagonal sites. Use the original guided routes. Test all architectures with their ordinary readings and with both current reserves hidden after release. Methods without access to current need after release must have a score of zero. A high reserve in free feeding does not by itself establish need-dependent return.

Average within each fit and give all eleven follow-ups equal weight. Use pointwise descriptive intervals from 32,768 resamples of whole paired fits with seed 877201. Results other than the named training and test comparison are secondary. Repeated world seeds for a trained agent are not new trained agents.

## Development check

We checked the six new training records for 227101 before continuing to 227102–227112. All three alternatives finished the fixed training run with a lower store below 0.2% of capacity late in training. Follow-up training began while we finished the evaluation code. We kept the plan, evaluation seeds, training settings and reporting rules above.

These are the [development results](../results/comparators/evaluation/227101.json.gz) on new worlds, excluded from inference. The first two numeric columns give the late lower store as a percentage of capacity. The last two are need-dependent first-arrival scores in percentage points. A zero can indicate a miss, a consistent choice, or errors that cancel successes.

| Training | Controller | Single sources | Repeating sources | Opposite | Diagonal |
|---|---|---:|---:|---:|---:|
| Single | Structured | 48.65 | 65.12 | +91.41 | +100.00 |
| Single | Lengths | 0.03 | 2.73 | −0.05 | 0.00 |
| Single | Recurrent | 0.03 | 2.79 | +0.54 | 0.00 |
| Single | Feedforward | 0.02 | 2.83 | 0.00 | 0.00 |
| Repeating | Structured | 11.17 | 63.50 | +15.53 | +58.40 |
| Repeating | Lengths | 0.01 | 8.88 | 0.00 | 0.00 |
| Repeating | Recurrent | 0.00 | 4.93 | 0.00 | 0.00 |
| Repeating | Feedforward | 0.00 | 6.89 | 0.00 | 0.00 |

The records include full command paths, the initial configuration and checks of motion and intake. We reproduced the development evaluation on the GPU, then reconstructed all consequences on the CPU. An independent CPU simulation from the same numerical seed draws different free worlds, giving 46.59% for the first entry. Use the recorded paths for cross-device audits.
