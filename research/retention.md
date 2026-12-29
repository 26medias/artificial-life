# When a memory helps, and when it becomes a liability

[Artificial Life](../README.md) · [Study 07 in the research log](README.md#07--is-a-bigger-memory-always-better) · [Glossary of brains and memory](../GLOSSARY.md#brains-and-memory)

> Suppose a meal hurts you, then you have to pick it out of a crowd of other meals much later. The animals here can store only a few encounters. What gets updated, what gets crowded out and what would it cost to remember more?

[Design and predictions](retention-design.md) · [Ten memory configurations](../alife/experiments/retention.py) · [All 50 evaluations](../results/retention/summary.json)

**A small store can keep an experience through many encounters if the other cues recur. A large store can preserve a harmful preference long after the world changes.** The key distinction is between elapsed time, the number of distinct cues and the rule used to replace old evidence.

We changed only the private memory mechanism in the five [trained hybrid policies](adaptation.md). No retraining took place. The networks have 6,725 parameters. Each starts each test with empty memory. The same sensor, private plastic matrix, endocrine regulation, working memory and action weights remain in use. Each reported value averages five fits, each exposed to the same 2,048 fresh worlds. The controls below refer to simulated organisms in the material sampling task.

![Behavior after a single exposure and after reversal, with the number of distinct distractors controlled](../results/retention/retention.png)

## Does a single contact still change a choice?

Force a new individual to contact a material. In one branch it benefits, in the other it is hurt. All other encounters and outcomes match across branches. At a test, measure the probability of choosing the original material from three options. Subtract the probability in the injured branch from that in the benefited branch. A positive contrast means the past outcome still influences the choice. A test does not write back into the history. Its displayed options are identical across branches.

In a separate reversal test, the original effect occurs eight times. It then reverses. Here the sign stays indexed by the **original** benefit. A negative result means behavior has changed in the new direction. Each observation includes fresh noise of standard deviation 0.09. The test never passes material identifiers to the controller.

| Memory | Bytes | 3 recurring | 12 recurring | 64 distinct | One reversed contact | Eight reversed contacts |
|---|---:|---:|---:|---:|---:|---:|
| Trained queue, 5 | 870 | .103 | .007 | .001 | −.347 | −.981 |
| Trained discount, 80 | 5,145 | .102 | .007 | .001 | −.288 | −.980 |
| Flat queue, 5 | 870 | .090 | .006 | .001 | +.434 | −.966 |
| Flat queue, 80 | 5,145 | .515 | .419 | .507 | +.665 | −.407 |
| Narrow queue, 5 | 870 | .128 | .009 | .001 | +.502 | −.997 |
| Narrow queue, 80 | 5,145 | .881 | .818 | .830 | +.789 | −.341 |
| Update, 5 | 870 | .847 | .009 | .001 | −.961 | −.994 |
| Update, 16 | 1,497 | .913 | .828 | .001 | −.961 | −.993 |
| Update, 80 | 5,145 | .913 | .835 | .690 | −.961 | −.993 |
| Slow update, 16 | 1,497 | .917 | .840 | .001 | +.275 | −.987 |

The first three performance columns all use **64 intervening contacts**. In the recurring conditions each distractor is sampled with replacement from a fixed collection. In the distinct condition each is a fresh draw. Even a single forgotten target can leave a weak signal in the other neural systems. The original five-entry queue displays that residual effect with three recurring distractors, including after its target entry has been evicted.

### What changed inside the memory?

- The trained queue discounts every older position by an additional factor of exp(−0.65). Its similarity kernel is exp(8 × (cosine − 1)). After 64 other contacts, an exact match receives less than one billionth of the fixed null mass of 0.1. Keeping the record alone does little.
- The flat queue removes that discount. The narrow queue additionally changes the similarity scale from 8 to 32. At 80 entries, narrowing raised delayed response with 64 distinct distractors from .507 to .830. Both queues can retrieve several obsolete records of a material alongside a new record.
- The update rule also uses scale 32. A write replaces the closest association when its cosine similarity reaches 0.90. Otherwise it inserts a new association and evicts the least recently written one if necessary. The slow version moves a matched key and value 25% toward the new observation, then normalizes the key. There is no assigned emotional meaning or action in the update rule. See [the implementation](../alife/neural/memory.py).

**At the original storage budget**, updating a close match raised the delayed contrast with three recurring distractors from .103 to .847. The five fits ranged from .091 to .110 for the trained queue and from .844 to .850 for the update. They still lacked the capacity to preserve a cue among 64 different distractors.

The largest store can hold all 65 events. Nevertheless the narrow queue beat immediate updating when every intervening cue was new, .830 versus .690. The same ordering held with exact repeats and no added noise, .898 versus .729. Distinct materials can have similar embeddings. This creates a potential cost of merging. We do not have evidence that all lost responses were caused by false merges.

## Can the organism benefit when it chooses its own encounters?

Now the organism chooses freely. A beneficial sample scores +1 and a harmful sample −1. The original task lasts 32 decisions, includes six materials and sometimes reverses. Each additional case lasts 96 decisions. At reversal, all effects change sign after decision 48. The high-noise case has six fixed materials and observation noise of 0.40. Scrambling breaks the correspondence between appearance and consequences.

| Memory | Original | Fixed 6 | Reverse 6 | Fixed 24 | Reverse 24 | High noise | Scrambled |
|---|---:|---:|---:|---:|---:|---:|---:|
| Trained queue, 5 | .586 | .748 | .677 | .281 | .248 | .552 | .003 |
| Trained discount, 80 | .597 | .766 | .695 | .308 | .271 | .563 | .003 |
| Flat queue, 5 | .580 | .751 | .677 | .293 | .259 | .582 | −.001 |
| Flat queue, 80 | .340 | .852 | .303 | .596 | .152 | .730 | .000 |
| Narrow queue, 5 | .602 | .784 | .705 | .316 | .277 | .482 | .000 |
| Narrow queue, 80 | .354 | .863 | .287 | .655 | .159 | .670 | .002 |
| Update, 5 | .645 | .858 | .789 | .340 | .297 | .483 | .000 |
| Update, 16 | .593 | .862 | .727 | .616 | .461 | .583 | .002 |
| Update, 80 | .593 | .862 | .727 | .651 | .377 | .644 | .002 |
| Slow update, 16 | .385 | .861 | .507 | .621 | .323 | .591 | .003 |

In 24-material worlds, the narrow 80-entry queue went from .717 in the last 16 decisions before the switch to −.659 in the first eight after. Even in the final 16 it recovered only to .137. The 16-entry update rule went from .678 to −.401 to .679 over the same intervals. Its whole-life reversal score ranged from .460 to .462 across fits versus .153 to .165 for the narrow 80-entry queue.

An individual can reverse one preference immediately **when forced to resample**. Free choice does not guarantee it will seek evidence about an option it remembers as harmful. Updating on contact also leaves other stale associations untouched. The result motivates testing whether a private signal of unexpected outcomes can change the influence of older evidence, particularly when consequences change together.

## Scope and reproduction

These are interventions in a controller trained with a short queue. Comparisons isolate immediate effects on that policy and cannot rank optimally trained architectures. The reported bytes count all persistent per-individual tensors, excluding the environment, transient computations and allocation overhead. Coupled histories isolate one event's influence, while the free-choice task allows those histories to diverge. A gap of 64 steps demonstrates bounded retention. This study does not demonstrate lifetime persistence in arbitrarily long simulations or inheritance of experiences.

Use the [framework setup](../FRAMEWORK.md). The full reference uses PyTorch 2.7.1 on CUDA with world seed 207071 and the [original weights](../results/adaptation/policies/). CPU evaluation of all ten configurations on training seed 401 differed by at most 0.000112 in the reported mean measures. Small probability differences can alter a chain of sampled actions. For a short CPU check use `--seeds 401 --worlds 64`.

```bash
python -m unittest tests.test_retention
python -m alife.experiments.retention --device cuda --out runs/retention.json
python -m tools.audit_retention runs/retention.json
python -m tools.audit_retention results/retention/summary.json
python -m pip install -r requirements-figures.txt
MPLBACKEND=Agg python tools/plot_retention.py
```

Each record contains means and standard errors across worlds, changes relative to the original queue with paired standard errors, and full free-choice mean curves. The summary section includes ranges and standard deviations over trained policies. The audit recomputes phase scores, contrasts and fit summaries.

---

**Related experiment** · [When should a creature stop trusting old memories?](modulation.md)
