# When the neighbor carries information back

[Artificial Life](../README.md) · [Study 22 in the research log](README.md#22--can-a-neighbor-remind-you-of-your-own-experience) · [Glossary of senses](../GLOSSARY.md#senses)

> Here a creature can smell what a neighbor releases but cannot smell its own trace directly. A message can still make a round trip. Change only the outgoing scent and watch what happens to the original sender.

An organism touches a material. It releases a chemical. The neighbor reacts and changes what comes back. Can that reply alter the **original organism's** later choice?

Yes, in some populations. In 64 new populations of siblings selected with two-way transmission, the exposed body chose the useful material **85.5%** of the time. Changing only the outgoing releases delivered to the partner brought that down to **31.6%**. No body could sense its own releases. Closing the return path eliminated the effect of the substitution in every trial.

![Impact on the sender by timing, variation over populations and private value of keeping the ability to release](../results/return-path/response.png)

## Follow one exposure through two individuals

Both bodies begin with eight inactive recurrent units and inherited weights. An incidental contact at tick zero affects one body. It receives the result at tick one. Both have the chance to take material at tick six. Each can release two kinds of chemical at a cost of .008 per unit. They measure only traces from the other body. The physical field and selective sensor access are programmed.

For each possible physical arrangement we ran a twin in which the same material had the opposite consequence. We kept the original experience. We replaced **only the deposits delivered from the exposed body to its neighbor** with those that body made in the twin. The neighbor could react freely. Its deposits reached the original body through ordinary diffusion. Both continued to make their own motor decisions. The source still paid for its own choices.

This exchange tests a loop. In the simpler [one-way measurement](signaling-design.md#a-dependence-between-diagnostics), the inexperienced neighbor must make the same choice as its twin, reversing its score. The exposed individual's private state still carries its own original experience. It can ignore, combine or rely on information from the neighbor. Its change in success is an empirical result.

## Did selection favor use of that loop?

Earlier [partner-only populations](field-memory.md) motivated this test. In those 128 populations the outgoing substitution reduced the exposed individual's success by .454 with sibling placement and .104 with independent parent draws. We treat this comparison as exploratory.

Following the [new design](return-design.md), we evolved another 256 populations from random neural weights. Each had 256 organisms and ran for 3,000 generations of mutation and selection on personal energy. In half the treatments only the exposed body's traces could reach the other. The exposed role could fall on either individual. In the rest, transport worked both ways. We tested all final populations with **two-way transmission**, including those for whom a return path was new.

| Transmission during selection | Parent draws | Source correct | Source after exchange | Drop | Neighbor correct |
|---|---|---:|---:|---:|---:|
| Two-way | Siblings | .855 | .316 | .539 | .846 |
| One-way | Siblings | .578 | .552 | .026 | .635 |
| Two-way | Independent | .737 | .633 | .104 | .596 |
| One-way | Independent | .631 | .625 | .006 | .523 |

The effect of the exchange was **30.56 percentage points larger** after two-way selection, averaging the two parent arrangements within each matched population index. The difference was positive in 62 of 64 indices. A descriptive 95% percentile interval was [26.34, 34.81] points. Resampling used the matched indices. Each index represents four populations. Each population's measurement covers all 32 assignments for each of 128 pairs. These repeated choices are dependent.

The difference was much larger among siblings (.513, interval [.438, .588]) than under independent sampling (.098, [.058, .142]). There is also a transfer cost. Tested under the one-way conditions in which they evolved, one-way sibling populations scored .749 at the source and .772 at the neighbor. Opening the return path reduced both scores on average. For independent parents the home scores were .793 and .540.

## Which events matter?

In two-way sibling populations, exchanging **only** the exposed body's tick-one deposit reduced its eventual success by .374. Exchanges at ticks two, three and four cost .119, .115 and .048 respectively. After the single substitution all later emissions remained live. The individual effects can overlap, so their sum need not equal the effect of exchanging the whole sequence.

- At tick zero neither body has received feedback. Exchanges at zero had no effect.
- Deposits at ticks five and six cannot reach the partner and return in time. No such exchange changed any exposed individual's intake.
- Returning the actual outgoing sequence reproduced every original action. Delivering the altered neighbor's releases directly reproduced the exposed individual's responses. With incoming transmission blocked, replacing outgoing releases changed none of its actions.
- In the two-way sibling populations, the neighbor's pre-decision releases differed between twins on 68.7% of trials. The source changed its intake on 54.8% of trials under exchange. In every population a changed intake required a changed incoming history.

## Does the benefit offset the price?

We separately disabled the focal organism's release actuator for the whole trial. We compared the effect on that same organism's account, including saved costs. With two-way transmission at test, organisms selected in two-way sibling pairs retained .544 extra energy units on average from having the actuator when exposed first, and .267 extra as neighbors. The gain averaged .406 over roles and was positive in 58 of 64 populations. With independent parent draws the mean gain was .066, positive in only 25 of 64. A minority of large improvements contributed heavily to the latter mean.

Organisms selected with one-way transmission lost energy on average from keeping the actuator under this two-way test, .152 units with siblings and .057 with independent parents. With the return path closed during testing, an individual's own release could never improve its own intake. In those trials it cost only the price of the chemicals released.

This is a causal contribution in a fixed pairing. Whether a rare mutant would spread depends on the population over many generations. A physical response loop alone cannot establish intent, recognition, reciprocity or learning a partner's convention during life. Here evolution shaped a pair of coupled circuits. There was no neural weight update during the interaction.

## Reproduce

The [original measurements](../results/return-path/original/) use genomes from the [pathway study](../results/channels/policies/). The [new genomes](../results/return-path/policies/) and [new paired ledgers](../results/return-path/fresh/) cover every selected population. The compressed ledger stores two success bits per intervention and both bodies' ternary emission sequences for ordinary and one-way transport. The summary records the query order, seeds, individual population differences and bootstrap estimates.

```sh
python -m alife.experiments.evaluate_return --audit --out results/return-path/original
python -m alife.experiments.evaluate_return --audit --out results/return-path/fresh
python -m tools.plot_return
```

To regenerate the measurements from published populations and then repeat selection from scratch on CPU, run the commands below. The [evaluator](../alife/experiments/evaluate_return.py) checks counterfactual actions before compressing them. The file audits check the retained choices, emission timing, summary statistics and impossible pathways.

```sh
python -m alife.experiments.evaluate_return --experiment original
python -m alife.experiments.evaluate_return --experiment fresh
python -m alife.experiments.return_path --resume
python -m alife.experiments.evaluate_return --experiment fresh --root runs/return-path --out runs/return-repeat
```

---

**Related experiment** · [Can a creature use its own scent as a reminder?](field-memory.md)
