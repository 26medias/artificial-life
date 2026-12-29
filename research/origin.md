# A chemical cue can evolve without a shared reward

[Artificial Life](../README.md) · [Study 16 in the research log](README.md#16--can-a-useful-scent-evolve-without-a-lesson-in-signaling) · [Glossary of evolution](../GLOSSARY.md#evolution)

> Imagine two neighbors with no common language. One has tasted something and can release chemicals. The other can smell them. Here their descendants inherit slightly different brains, and an individual’s own energy determines its chance to leave offspring.

In populations starting with random synapses, a neighbor that had never encountered either material selected the beneficial one **82.0%** of the time when paired with a sibling. With independently sampled parents it succeeded **75.2%** of the time. Blocking chemical transmission brought both to exactly 50%. Putting a member of a different population in the same physical position also brought the average near chance.

A more surprising result came from the populations raised with no opportunity to smell a neighbor. Opening the link for the very first time yielded **63.0%** correct. An individual that can benefit from its own chemical trace may leave useful information available to others as a side effect.

[Design and predictions](origin-design.md) · [All genomes](../results/origin/policies/) · [All choices and releases](../results/origin/evaluation/) · [Run one pair](../examples/inheritance.py)

![Selection curves, distribution of population outcomes and effects of changing partners](../results/origin/selection.png)

The horizontal dashed line is chance. In the left panel, each population experiences its usual chemical environment. Center and right, all have access to each other's scent. “Fixed” permits selection among founding genotypes with mutation disabled. “Drift” retains mutation with equal reproductive weights.

## From a local measurement to a different decision

Run `python -m examples.inheritance` to examine pair zero of population zero, seed 101009, selected in sibling pairs. The example rebuilds these two individuals on a 13 by 13 grid using their archived neural weights. When the first material helps, the exposed individual releases tracer one once, at tick one. When the same material hurts, it stays silent. The neighbor emits nothing in either case. These two lives are recorded in `runs/inheritance/shared-0.jsonl` and `shared-16.jsonl`, alongside their isolated counterparts.

| Consequence of the first material | Exposed releases across seven ticks | Neighbor's chosen port, shared | Neighbor's chosen port, isolated |
|---|---|---:|---:|
| Benefit | 0 1 0 0 0 0 0 | 0 | 1 |
| Injury | 0 0 0 0 0 0 0 | 1 | 1 |

With other arrangements of the sites, the preferred **port** can change. Across all 32 combinations this neighbor gets the material right 32 times with the link and 16 times without it. Other populations can use quite different responses, including no useful response. Tests compare all the decisions of this pair and three others with the optimized population evaluator.

## What changed over generations?

Each of 384 independent population runs began with 256 individuals. We matched random streams by index across six treatments. Each life occupied one of 128 two-body patches. The first contact was involuntary, with a 50% chance of benefit. Either of two neighboring sites could supply the next contact. Initial material, which one helped, position at the ports and which body had the first contact all varied. A private controller read its immediate surfaces, local scent, contact and consequence. It could stay silent or emit either of two neutral tracers. No input identified a partner or assigned meaning to a tracer.

We supplied the opportunity and timing, metabolism, actuators, sensor transduction, recurrent architecture and a parent lottery. Each parent contributed offspring in proportion to its **own** final energy except in the drift control. Tracer release cost .008 per unit. One expected mutation per birth modified the 163 inherited parameters. The eight private activations and all environmental traces started empty each life. There were no gradient updates. Individuals could change their neural activity after experience. Selection could change how the next generation used those experiences.

After 3,000 generations we froze every genome. The measurements below use every pair in all 32 combinations of the five binary features, for 1,572,864 pair trials per intervention. We reduce these to 64 population means per condition. The worlds enumerate the training distribution, so high performance here establishes no capacity to handle new kinds of material.

| Evolution condition | Exposed, shared | Neighbor, shared | Range of neighbor scores | Populations ≥ .90 | Neighbor, original partners isolated |
|---|---:|---:|---:|---:|---:|
| Independent draws | .841 | .752 | .500–.973 | 9 | .500 |
| Force same parent 10% | .863 | .783 | .500–.979 | 12 | .500 |
| Siblings | .859 | .820 | .500–.994 | 26 | .500 |
| Chemical isolation, siblings | .750 | .630 | .442–.999 | 3 | .500 |
| Equal weights, siblings | .501 | .500 | .383–.567 | 0 | .500 |
| No mutation, siblings | .617 | .570 | .500–.750 | 0 | .500 |

The sibling advantage over independent draws was **6.84 percentage points**, positive at 45 of 64 matched indices. The 95% percentile bootstrap interval was 2.73 to 10.89 points, resampling those indices. See the [64 differences](../results/origin/evaluation/summary.json) under `summary.siblings_minus_mixed`. The interval is conditional on this particular reproductive system, body and world.

## What made the neighbor successful?

| Intervention on the test | Independent | Siblings | Raised in isolation |
|---|---:|---:|---:|
| Same founders before evolution | .500 | .500 | .500 |
| Final pair, normal chemistry | .752 | .820 | .630 |
| Prevent the exposed body from releasing | .500 | .500 | .500 |
| Prevent only the neighbor from releasing | .715 | .759 | .690 |
| Replay partner releases from the opposite assignment | .248 | .180 | .370 |
| Rotate partners within the population | .751 | .812 | .628 |
| Rotate partners across populations | .504 | .499 | .495 |
| Separate the bodies by three cells | .520 | .518 | .522 |
| Fill the sites at tick three | .621 | .608 | .576 |

These are the neighbor's beneficial intake rates. Across signs with the same physical arrangement, the unexposed body's entire input history under opposite replay matches its other life. Success therefore complements its intact success exactly. We checked this on every paired trial. The replay threshold in the design adds no independent evidence to the count above.

Exchanging partners within the population preserved most of the benefit. Exchanging them across populations did not. That result is consistent with locally compatible ways of producing and using a trace. The test rotates the second member by one population within each block. It does not test all possible pairings. A larger separation changes both intensity and arrival time.

## The sender also benefits from its own chemistry

The previously exposed body in the sibling condition scored .859 under normal chemistry. Blocking transmission between the bodies left .801. Preventing it from releasing anything left .542. Removing its access to its own scent while replaying the partner's usual output gave .638. In the isolated lineages, the exposed body scored .849 at home and .750 when the channel opened. A potentially useful public cue can interfere with the source's own behavior.

The results support experience-dependent transfer through a local field. They leave open how often selection directly favored the effect on a neighbor. In the independent treatment only .42% of final-generation pairs on average shared an immediate parent over the last 100 generations. By generation 500, however, 58 of 64 populations in that treatment and 63 of 64 sibling populations had just one surviving founding line. All had a single founder by the end. Descendants could still differ through mutation. Forcing a common parent changes the number of parent draws as well as relatedness. These data cannot separate those effects or establish intentional communication.

[The next study](field-memory.md#does-a-private-trace-become-useful-to-a-neighbor) separates selection on access to one's own scent from selection on access to a partner. [A second intervention](persistence.md) follows old deposits after a one-time exchange, allowing subsequent emissions to change.

## Reproduce

Use the [CPU installation](../README.md#reproduce). The archived endpoints include all 98,304 individuals, their founding line labels and 100-generation histories. Each compressed evaluation file contains integer choices indexed by population, trial and pair. Bit zero denotes success by the exposed body, bit one success by its neighbor. Release codes store chronological base-three digits starting from the least significant, ordered exposed then neighbor.

```bash
python -m examples.inheritance
python -m alife.experiments.evaluate_origin --audit --out results/origin/evaluation
python -m alife.experiments.evaluate_origin --root results/origin/policies --out runs/recheck-origin
python -m alife.experiments.origin --resume
python -m alife.experiments.evaluate_origin
python -m unittest tests.test_origin tests.test_origin_assays tests.test_founder_genome
```

The second command verifies measurements from archived choices. The third independently regenerates choices from the saved genomes. The fourth and fifth repeat evolution and its evaluation. To generate the figure from the published data, install NumPy and Matplotlib and run `python -m tools.plot_origin`.

---

**Related experiment** · [Can a creature use its own scent as a reminder?](field-memory.md)
