# Who gets bitten if we warn the second swimmer?

[**Try a warning →**](https://26medias.github.io/artificial-life/vivarium.html?chase=4&case=46135) · [Inside a swimmer](../POND.md) · [Glossary](../GLOSSARY.md) · [Study plan](two-swimmers-design.md) · [Research log](README.md)

Two swimmers are in the path of a predator. Pip has been bitten before. Moss has just arrived. Give Moss a copy of Pip’s bite memory and both escape. Now move Moss a little farther out of the way. **The same warning gets Moss bitten.**

[![The biter aims at Pip twice. At the first starting position a warning saves Moss. Farther aside, the warning causes a bite.](../results/guide/warning.gif)](https://26medias.github.io/artificial-life/vivarium.html?chase=4&case=46135)

These are two selected examples with the same trained brain in pond 46135. Watch both sides through the end. Each freezes at its own bite or miss. Try **Farther aside** and **A little aside** to go back and forth.

[**What if we let the swimmers start a family?**](firstborn.md) In the next test we wait for actual births. The baby can be anywhere in the pond when the biter returns.

## Who benefits?

If you’re adding a warning system to a simulation, you might start by counting how often the animal you warned gets hit. **That count misses what happens to everyone else.**

We trained multiple copies of the same kind of brain from different starting weights. We kept the brain used to develop the example separate. With the other seven, we played 8,960 encounters twice. The only change was whether the newcomer had the warning.

| How the chase ended | No warning for the newcomer | With a warning | What changed |
| --- | ---: | ---: | ---: |
| Newcomer bitten | 7,603 | 7,283 | 320 fewer |
| Original swimmer bitten | 28 | 221 | 193 more |
| Both escape | 1,329 | 1,456 | 127 more |

Four brains helped the newcomer on average. Three made things worse. **One brain, B, accounts for 192 of the 193 extra bites on the original swimmer.** Another set of brains could easily give a different answer.

[**Watch brain B in pond 46002 →**](https://26medias.github.io/artificial-life/vivarium.html?chase=0&case=46002&net=B) The first animal is still called Pip and the newcomer is still Moss. Both now use brain B. Without a warning, Moss is in the way and gets bitten. With a warning, Moss gets away. Keep watching the biter. It reaches Pip.

Open **How often does a warning help?** In this position, with Moss directly in front, the warning changed who got bitten in 81 of B’s 256 ponds. It prevented a bite altogether in only three. Select **Other animal bitten** to see another case. Now choose **Hidden from Pip**. Moss can still intercept the attack. Watch what happens to the count.

## How can a change in Moss’s memory affect Pip?

[Step through the original surprise in pond 87](https://26medias.github.io/artificial-life/vivarium.html?chase=12&move=0). Pip remembers a bite and has already watched the biter aim. We add Moss just before it lunges. The first request from Pip’s brain is identical in the two copies. Moss starts to move a little differently right away.

| Strokes since Moss arrived | What you can check |
| ---: | --- |
| [4](https://26medias.github.io/artificial-life/vivarium.html?chase=12&move=4) | Pip’s two positions first start to differ. The swimmers have yet to touch. |
| [15](https://26medias.github.io/artificial-life/vivarium.html?chase=12&move=15) | In the pond with the warning, the swimmers’ bodies meet. |
| [18](https://26medias.github.io/artificial-life/vivarium.html?chase=12&move=18) | In that same pond, the biter catches Pip. |
| [27](https://26medias.github.io/artificial-life/vivarium.html?chase=12&move=27) | The biter misses both animals in the other pond. |

[Hide Moss from Pip](https://26medias.github.io/artificial-life/vivarium.html?chase=12&hidden=1). This lets light through Moss on the way to Pip’s eye. Moss can still see, swim, bump into Pip and be bitten. Now Pip follows the same path in both copies and both animals escape. A visual change can reach the other animal before a physical collision. The [earlier eye experiment](line-of-sight.md) shows how a nearby swimmer can change a turn even with the biter in full view.

We found the pond 87 example while exploring. It inspired [a plan we recorded before measuring fresh ponds](https://github.com/26medias/artificial-life/commit/e110ce9). Its timing differs from the study below. The two examples in ponds 46135 and 46002 were selected from the completed study to show contrasting outcomes. You can inspect other cases using the same controls.

## The test in new ponds

We asked whether a newcomer would get bitten less often with a warning. A **warning** here means a copy of a single contact record. It pairs the appearance of a surface with the change in the body at contact. We supply this record. The animals have no way to decide whether to send it.

1. Use eight saved brains, each in ponds 46001 through 46256. Both swimmers in a pond share the same trained connections. They have separate bodies and memories.
2. Let the first swimmer’s brain run for four quiet seconds, give it the experience of one bite and bring back the biter. Use the [same preparation](second-chances.md) every time. At release, energy and health are both 65%. Measure what happens to the original swimmer alone.
3. Start a newly hatched swimmer 1.4 units away. Try directly between the first animal and the biter, then 22.5° and 67.5° to either side. The biter gets 12 decisions to aim at the original swimmer, then charges in a straight line. Either body can be bitten. The attack ends after the first bite or a miss, by decision 39.
4. Play each start twice. The newcomer first gets an empty memory, then the copied warning. The original keeps its own memory. Repeat both tests with the newcomer invisible to the original. The host checks that the original’s first image and movement request match across warnings. When the newcomer is invisible, they must also match the lone control.

That gives 256 × 8 × (1 + 5 × 4) = **43,008 chases**. No starts were excluded. Every initial comparison passed. We ran the full set twice and matched every recipient and decision number. The controller receives light, body readings and previous contact. No one tells it which swimmer is the target.

## Does the effect repeat across brains?

Each row below covers 1,280 visible starts. A positive difference means the warning lowered the newcomer’s bite rate. The last column counts the change in percentage points. For example, a fall from 60% to 50% would be a benefit of 10 points.

| Brain | Original bitten, before → after | Newcomer bitten, before → after | Both safe, before → after | Benefit to newcomer |
| --- | ---: | ---: | ---: | ---: |
| Pip, development | 1 → 0 | 1,206 → 1,082 | 73 → 198 | +9.69 |
| A | 5 → 6 | 1,274 → 1,259 | 1 → 15 | +1.17 |
| B | 23 → 215 | 668 → 204 | 589 → 861 | +36.25 |
| C | 0 → 0 | 1,028 → 1,114 | 252 → 166 | −6.72 |
| D | 0 → 0 | 1,134 → 1,228 | 146 → 52 | −7.34 |
| E | 0 → 0 | 1,229 → 1,164 | 51 → 116 | +5.08 |
| F | 0 → 0 | 1,022 → 1,131 | 258 → 149 | −8.52 |
| G | 0 → 0 | 1,248 → 1,183 | 32 → 97 | +5.08 |

Our planned comparison gave the other seven brains equal weight. The newcomer’s bite rate fell from 84.85% to 81.28%, a mean benefit of **3.57 points**. The descriptive 95% interval runs from **−5.02 to +15.38**. To get that interval, we repeatedly sampled seven whole brains with replacement, held the ponds fixed and averaged the seven effects. We used 32,768 samples with seed 365021.

That wide range includes harm. As a check after seeing the results, leaving out brain B gives a mean of **−1.88 points** for the remaining six. The evidence for a general benefit is weak. The rest of the comparisons help explain the result.

## Which changes canceled each other out?

Read across each row to see where the same encounters ended up after a warning. The first table covers the seven follow-up brains with both animals visible.

| Without a warning ↓ With one → | Original bitten | Newcomer bitten | Both safe |
| --- | ---: | ---: | ---: |
| Original bitten | 16 | 3 | 9 |
| Newcomer bitten | 188 | 6,923 | 492 |
| Both safe | 17 | 357 | 955 |

The warning prevented 501 bites and caused 374 new ones. A further 191 changed recipient. Of the 188 bites that moved from newcomer to original, 186 came from brain B. In 7,894 pairs the same swimmer was bitten or both escaped twice. The timing could still differ.

With the newcomer **hidden from the original**, the corresponding table looks different.

| Without a warning ↓ With one → | Original bitten | Newcomer bitten | Both safe |
| --- | ---: | ---: | ---: |
| Original bitten | 42 | 26 | 0 |
| Newcomer bitten | 64 | 6,962 | 800 |
| Both safe | 0 | 198 | 868 |

Here the warning spared newcomers 640 bites overall. Original swimmers took 38 more. The number of shared escapes rose by 602. Making the newcomer invisible can also reveal a biter behind it. This control changes more than the view of a neighbor.

**Alone**, the original swimmer escaped every time for Pip and for B through G. Brain A was bitten 222 times in 256 ponds. The very low bite count for A’s original swimmer when a newcomer is present becomes easier to understand when you see how often the newcomer is hit instead.

<details>
<summary>Separate the five starting positions and both visibility conditions</summary>

Each row counts 1,792 starts across A–G. Left and right are measured from the original swimmer looking toward the biter. Numbers before and after the arrow give counts with empty memory and with the copied warning.

| Newcomer’s position | Original bitten | Newcomer bitten | Both safe |
| --- | ---: | ---: | ---: |
| In front | 0 → 81 | 1,792 → 1,708 | 0 → 3 |
| Right 22.5° | 1 → 77 | 1,729 → 1,555 | 62 → 160 |
| Left 22.5° | 11 → 42 | 1,751 → 1,538 | 30 → 212 |
| Right 67.5° | 9 → 10 | 1,124 → 1,253 | 659 → 529 |
| Left 67.5° | 7 → 11 | 1,207 → 1,229 | 578 → 552 |
| Hidden, in front | 0 → 0 | 1,792 → 1,634 | 0 → 158 |
| Hidden, right 22.5° | 0 → 0 | 1,709 → 1,531 | 83 → 261 |
| Hidden, left 22.5° | 0 → 0 | 1,777 → 1,527 | 15 → 265 |
| Hidden, right 67.5° | 51 → 68 | 1,233 → 1,268 | 508 → 456 |
| Hidden, left 67.5° | 17 → 38 | 1,315 → 1,226 | 460 → 528 |

The [placement table](../results/two-swimmers/placements.csv) gives the same counts and all nine transitions by network, including Pip. [Network totals](../results/two-swimmers/networks.csv) include the lone controls. When hidden, Pip’s newcomer took 1,251 bites without a warning and 1,216 with it. Neither original was bitten in those copies.

</details>

## What can we say about social behavior?

A memory in one animal can change the fate of another through ordinary sight and movement. That matters when testing an intervention in a crowd. Count injuries to everyone and check who was spared.

The predator always aims at the original swimmer, makes one straight charge and leaves after one bite. Newcomers always start nearby, on the side facing the biter. The experiment makes interception especially likely. It cannot tell us what would happen with a predator that tracks or attacks repeatedly. A bite in this test reduces health without killing the animal. We measured immediate injury, leaving survival over a lifetime open.

These brains were trained for individual survival. There is no evidence here that an animal intended to protect another, learned to issue a warning or recognized the other animal’s goal.

## Reproduce

[Simulation](../docs/two-swimmers.js) · [Control checks](../tools/two_swimmers.cjs) · [Analysis](../tools/two_swimmers_report.py) · [Raw trials](../results/two-swimmers/trials.json.gz) · [Summary](../results/two-swimmers/summary.json)

Use Node 24 for the first command in the [creature kit](https://26medias.github.io/artificial-life/creature-kit.zip) or a full checkout. The others use the full checkout and [Python environment](../README.md#reproduce).

```bash
node examples/two-swimmers.cjs
python -m tools.two_swimmers_report --check
python -m tools.two_swimmers_report --replay --check --workers 4
```

The second command rebuilds the tables and browser index from the saved encounters. The third repeats the actual chases. In the raw trials, each pair is a recipient and decision number. `first` names the original swimmer, `second` the newcomer and `safe` a miss. The five offsets count directions of 5.625° each. The [browser index](../docs/two-swimmers.json) holds one digit per pair. Divide by three to get the outcome before the warning as the integer quotient and the outcome with a warning as the remainder, in the order listed in the file. It selects a pond to replay. The browser runs both animals again and checks the results.
