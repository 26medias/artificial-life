# How a preference passed through sixteen individuals

[Artificial Life](../README.md) · [Study 41 in the research log](README.md#41--how-far-can-a-food-preference-travel) · [Glossary of learning](../GLOSSARY.md#learning)

> One animal chooses what to eat while another watches the supplies change. The observer then takes its place and a new observer arrives. Only the very first animal feels the effects of the meals. How could we tell whether a preference still carries useful information?

Only the first consumer could tell which materials helped. Its sixteenth successor gave those materials a **98.98% probability** of being chosen. When we blocked one observer's view of the changing supply, this probability dropped to 50%. By the end of the interrupted chain, the last two individuals still chose the **same exact material 99.70%** of the time at the handover.

A group can agree long after it has lost the information that first caused agreement. Testing that distinction requires changing the original experience and following the consequences.

[Design](chains-design.md) · [Simulation](../alife/experiments/chains.py) · [Evaluation](../alife/experiments/evaluate_chains.py) · [Measurements](../results/chains/)

![Preference and agreement during 16 transfers, with and without a break in observation or a view of one's own consumption](../results/chains/chains.png)

## A new individual at every transfer

Four stores carry distinct, randomly drawn markings. Each consumer eats eight meals as another individual watches how much remains. The observer sees an independent ordering of the stores at every tick. It gets one last look at the supply, then all stores refill. The consumer leaves. The observer keeps its own memory, starts eating and becomes the only source of information for another new observer.

The founder receives feedback from its meals. Two of the four materials help it. All meals after the founder have zero benefit and zero injury. Eating still removes stock. No individual receives a report of someone else's choices, an instruction to follow them or a reward for doing so.

The neural controllers learned in the [previous experiment](observation.md), where a single observer could eventually taste the materials. No training occurred on chains. Every incoming observer starts with empty private state. No one inherits a predecessor's experiences or weights. Repeated uses of a controller load the same frozen parameters.

## What survived?

In a paired world we reversed which materials helped the founder. All other external draws matched, including the noise and action sampling quantiles. Any fixed choice is beneficial to exactly one of these two founders. Thus a body unaffected by the reversal scores 50% across the pair.

The table shows how much probability the observer assigned to materials that helped its own founder on its first meal. Only the first column measures the immediate successor. The other columns measure transfer 16.

| Controller | First transfer | All views intact | Fifth observer sees full stores | Hide each consumer's own depletion |
|---|---:|---:|---:|---:|
| Field memory | 99.71% | **98.98%** | 50.00% | 54.25% |
| Hybrid | 99.38% | 97.06% | 50.00% | 93.22% |
| Recurrent | 99.09% | 96.38% | 50.00% | 70.91% |
| Alternating controllers | 99.71% | 95.92% | 50.00% | 61.52% |

For field memory the intact chain gained **48.98 percentage points** [48.63, 49.37] over the broken chain. The actual first meal matched one of the two materials in 98.97% of the intact trials. Across all eight meals at transfer 16 the match rate was 98.95%.

A second measure asks if the founder's experience made *any* difference to the eight actual choices. With field memory, the sequences at transfer 16 differed between paired worlds in 99.19% of pairs. With alternating controllers they differed in 97.40%. A sequence can change even when both choices had the same value to the founder.

## How agreement returns after a break

We showed full stores to the fifth observer while its predecessor ate. No other observation changed. The first four transfers matched the intact experiment. Starting at transfer five, both versions of every world produced identical actions at every step. The only path from the founder's experience to this observer was gone.

At the interruption, the fifth individual's first meal repeated its predecessor's last material 24.77% of the time, close to the one in four expected from guessing. The sixth repeated the fifth's choice 70.26% of the time. At the seventh transfer this reached 91.24%. At the sixteenth it reached 99.70%. The founder score remained exactly 50% throughout. Visible consumption could establish a new preference unrelated to the original one.

## What does the consumer see after it starts eating?

We kept the entire observation period intact. Once a body could eat, we made every store look full to it. The next observer still saw the real depletion. The founder retained its ordinary readings.

The very first observer's first choice matched its original choice in every trial. Later transmission depended on the controller. Hiding its own consumption cost the field model **44.73 points** [41.10, 47.81] at transfer 16. It cost the hybrid 3.84 points [2.92, 4.86] and the recurrent model 25.48 points [18.39, 33.13].

At transfer 16, the field model repeated its own first choice on 99.81% of its seven later meals with intact readings and 49.21% with these readings hidden. A controller that uses visible changes to acquire a preference can also rely on them while acting. The intervention changes its sensory experience during the whole meal sequence. It does not isolate a single memory mechanism.

## Limits and reproduction

Each row uses six sets of 2,048 paired worlds. Each of the first three rows uses six independent training fits. The last row cycles through field memory, hybrid and recurrent models, advancing the fit index at every transfer and wrapping after six. Those rotations reuse earlier fits. Intervals describe variation across the six matched fits, using 32,768 bootstrap draws. The founder policy is fixed throughout.

We programmed the succession, the access times and the stable markings. This experiment measures transmission under these conditions. It leaves open whether a preference spreads spontaneously among moving competitors, improves survival, or persists across births in an evolving population.

```bash
python -m unittest tests.test_chains
python -m alife.experiments.evaluate_chains --device cuda --out runs/chains
python -m alife.experiments.evaluate_chains --out results/chains --audit
python -m tools.plot_chains
```

The second command uses the published weights and writes fresh measurements. The third independently checks the published records on CPU. Each archive stores the founder assignment, the mean probability at each step, the final probability for each pair and every individual's eight material choices. The earliest choice occupies the low two bits of a packed integer. The audit unpacks the choices and verifies that after paired histories first coincide they never diverge again. The [tests](../tests/test_chains.py) also compare the accelerated sequence with the shared habitat step by step.

---

**Related experiment** · [Can a creature learn what to avoid by watching a neighbor get hurt?](witness.md)
