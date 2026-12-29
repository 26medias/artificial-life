# Does an inherited way of valuing an experience help a lineage compete?

[Artificial Life](../README.md) · [Study 91 in the research log](README.md#91--can-a-family-benefit-from-the-way-its-ancestors-valued-a-meal) · [Glossary of evolution](../GLOSSARY.md#evolution)

> Two families share the same food. They can differ in how the cost of feeding a child affects what the parent learns. A trait that spread in the past gets a fresh test against a rival on the same ground.

An inherited adjustment to the cost of producing offspring spread in the [source populations](valuation.md). In a direct contest, descendants with that adjustment outnumbered their rivals by **0.29 living bodies** on average. The 95% interval **[−0.19, 0.75]** includes a loss. The strongest result in this setting came from keeping the energy contribution to learning. Removing it gave the original family an advantage of **8.92 bodies**. Much of that advantage disappeared when we let the bodies move.

[Design](lineage-test-design.md) · [Census table for every contest type](../results/lineage-test/census.csv) · [Per-fit estimates](../results/lineage-test/summary.json) · [Competition code](../alife/experiments/rivals.py)

![Removing the full private update has a much larger effect than removing the outflow weight in an anchored population. The difference shrinks in the moving body.](../results/lineage-test/lineage-test.png)

## A rival from the same genome

For each donor, start a fresh world with six founders bearing its inherited coefficients and six bearing the same coefficients with one targeted change. Founders begin with full access to their shared trained controller and **no acquired weights or memories**. They can learn during life. They pay for their newborns out of their own stores. The coefficients pass to descendants without further mutation. A family label is visible only to the observer.

Repeat on the same ground and draws with the two sets of starting positions exchanged. This balances initial placement. Once actions differ, the environment and even which individuals receive which draws can differ. The otherwise identical contest gave a paired difference of exactly zero at every census for every fit.

Use each of 16 pairs of fitted controllers. They have different [regulatory dynamics](hunger.md). Both use a short sensory history and can see the preceding concentrations. The latent controller also has passive retention and inhibition. From every occupied world of the anchored population with full expression after 2,048 decisions, we sampled two living donors with replacement. Of 1,024 source worlds per controller type, **763** with immediate regulation and **705** with latent regulation could supply donors. Even the smallest contributing fit supplied 30 worlds. New contests include every extinction. Source extinctions could supply no genome.

## The primary contest

A successful transfer takes five units from each of energy and integrity. A private learner observes weighted changes in these stores and the total outflow. Its outflow coefficient can offset some of the apparent loss. For the rival, set just this coefficient to zero. The same ten units still leave the body. In this habitat such a transfer always corresponds to a birth.

The planned test uses immediate regulation, anchored bodies and a replenishment probability of 0.30. Count living bodies with the original coefficients minus those with the changed coefficients after 512 decisions. No founder can live past 192. Original and rival each started at six. Births and deaths below are cumulative differences.

| Step | Original | Rival | Difference | Extra births | Extra deaths | Both present | Only original | Only rival | Neither |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 64 | 6.20 | 6.21 | −0.01 | 0.04 | 0.05 | 88.81% | 5.32% | 5.35% | 0.53% |
| 128 | 7.12 | 7.08 | 0.05 | 0.38 | 0.33 | 77.01% | 10.46% | 11.20% | 1.33% |
| 256 | 7.19 | 7.01 | 0.18 | 1.08 | 0.90 | 52.15% | 23.08% | 22.08% | 2.70% |
| 512 | 7.23 | 6.94 | 0.29 | 3.58 | 3.29 | 27.40% | 34.37% | 33.09% | 5.15% |

Averaging can hide large losses. In 67% of contests only one family remained at step 512. The frequencies of a sole surviving original and a sole surviving rival were similar. The original produced more offspring on average and lost almost as many more individuals.

## Which parts of the measurement mattered?

Each cell gives original minus rival at step 512. The columns use the same donors within each controller type. The moving bodies inherit coefficients from the anchored population. No further selection of donors takes place.

| Change in rival | Immediate, anchored | Latent, anchored | Immediate, moving | Latent, moving |
|---|---:|---:|---:|---:|
| Identical | 0.00 | 0.00 | 0.00 | 0.00 |
| No outflow | 0.29 | 0.24 | −0.07 | −0.24 |
| No integrity | −0.38 | −0.21 | −0.42 | −0.96 |
| No integrity, matched payment | −0.56 | −0.10 | −0.49 | −0.78 |
| No energy | 8.92 | 7.49 | 0.28 | 1.84 |
| No private update | 11.10 | 8.53 | −1.02 | 1.58 |

The immediate anchored line outnumbered the rival without energy feedback in all 16 fits, with interval [8.22, 9.55]. It beat the rival without any private motor update by 11.10 [10.43, 11.85]. For the same donors in moving bodies these differences were 0.28 [−1.00, 1.73] and −1.02 [−3.22, 1.46]. The shared controller and associative memory stay active even in the last row.

Integrity changes with injury, repair and payment. Given weights `a` on energy, `b` on integrity and `c` on outflow, the payment contributes `10 × (c − (a + b) / 2)` to the unscaled change. The matched rival sets `b` to zero and replaces `c` with `c − b / 2`. This preserves that contribution even if the adjusted coefficient goes beyond the mutation bounds. The adjusted rival led by 0.56 [0.26, 0.87] in the immediate anchored comparison. This exploratory comparison leaves physical damage and sensation intact. It cannot tell us whether injury itself is attractive.

## Change the ground

The original CUDA sample and a second CPU sample used the same donors and integer seeds. The two devices generate different ground and random draws. We added the second sample after seeing opposite results in the first fit. Counts below show mean differences by fit.

| Fit | CUDA | CPU | Fit | CUDA | CPU |
|---:|---:|---:|---:|---:|---:|
| 187117 | −0.75 | 1.22 | 187125 | 0.29 | 1.06 |
| 187118 | −0.54 | 0.96 | 187126 | 1.31 | 0.35 |
| 187119 | 1.22 | 0.66 | 187127 | 0.79 | −0.41 |
| 187120 | −0.26 | 2.45 | 187128 | 0.97 | 0.31 |
| 187121 | 0.51 | 0.23 | 187129 | 0.73 | −1.21 |
| 187122 | 0.84 | 1.05 | 187130 | −1.71 | −0.66 |
| 187123 | −1.08 | −0.85 | 187131 | 2.08 | 0.99 |
| 187124 | 0.42 | −0.21 | 187132 | −0.12 | 0.90 |

The original led on 10 of 16 fits on CUDA and 11 of 16 on CPU. The [CPU mean](../results/lineage-test/cpu/pair-summary.json) was 0.43 [−0.01, 0.87]. Both samples share the fitted controllers. In [matched replay of the first fit](lineage-test-design.md#matched-device-replay), changing hardware while copying the same inputs preserved every discrete decision in both samples.

The first six pairs of source populations had informed the hypothesis. Their CUDA difference was 0.17 [−0.39, 0.74]. The remaining ten gave 0.37 [−0.32, 0.99]. On CPU the same split gave 1.10 [0.61, 1.70] and 0.03 [−0.45, 0.50]. The broad uncertainty makes the magnitude of an outflow advantage hard to establish. The direct contest tests a change in the genomes of survivors at equal starting frequencies. It cannot tell us how well a rare variant invades or how the change would have affected the original ancestors.

## Replication

Average paired assignments, then the two donors, eligible source worlds and whole fits. Intervals use 32,768 paired resamples of the sixteen fits and are pointwise. Reuse that procedure on the smaller subsets. The [census table](../results/lineage-test/census.csv) uses fractions for presence and cumulative counts or amounts for all other variables except current living counts. `delta` and `advantage` subtract the rival. `stride` is the moving body. `matched` adjusts the payment. `no_export` removes the outflow weight.

Use the [repository environment](../README.md#reproduce), including the [source policies and populations](../results/valuation/) and both [competition samples](../results/lineage-test/). The audit checks lineage balances, parent and descendant counts, occupancy, recovery of the donor sample and the position reversal control. Reproducing the trajectories also runs the birth, reset and transmission checks.

```bash
python -m unittest tests.test_rivals tests.test_lineage_transfer
python -m alife.experiments.rivals --out results/lineage-test --audit
python -m alife.experiments.rivals --out results/lineage-test/cpu \
  --arms immediate.anchor.same immediate.anchor.no_export --audit
python -m alife.experiments.rivals --out results/lineage-test --device cuda --capture 4 --reproduce
python -m alife.experiments.rivals --out results/lineage-test/cpu \
  --arms immediate.anchor.same immediate.anchor.no_export --reproduce
python -m tools.plot_lineage_test
```

---

**Related experiment** · [Can evolution change what counts as a reward?](valuation.md)
