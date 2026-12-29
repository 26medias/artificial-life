# Can four quiet seconds change a life?

[**Run the experiment →**](https://26medias.github.io/artificial-life/brain.html#signals) · [How the brain works](../README.md#inside-pips-brain) · [Glossary](../GLOSSARY.md) · [Design and follow-up](second-chances-design.md) · [Research log](README.md)

A swimmer has learned that a certain moving shape hurts. It sees the shape coming back. In [one test](swimming.md), it got away **every time**. In [another](timing.md), the very same brain **never escaped**.

The biggest clue was something that could happen in an empty pool. Let this swimmer wait four seconds **before it has ever seen the biter**. Its next warning will be just as fresh and it will be just as healthy, yet most of the escapes disappear.

## Change one number

<a href="https://26medias.github.io/artificial-life/brain.html?restore=4#signals">
  <picture>
    <source media="(max-width: 680px)" srcset="../results/guide/narrow/endocrine.png">
    <img src="../results/guide/endocrine.png" alt="After a four-second wait, the same three recent frames and four internal signals drive the two swimmers. We replace just the last signal in one swimmer. At the charge, that swimmer is almost four times as fast.">
  </picture>
</a>

1. [Open pond 87 with both swimmers waiting](https://26medias.github.io/artificial-life/brain.html?restore=4#signals). Each remembers the bite. When the biter returns, we give the right swimmer one number from a copy that skipped the wait. The rest of the brain and the world begin identical.
2. Choose **Pause at the charge**. The red jaws are about to follow the dashed line. The swimmer on the left is moving at 0.27 units per second. The one on the right has reached 1.02. Resume the chase. Only the one on the right gets away.
3. [Try the same change with Pip](https://26medias.github.io/artificial-life/brain.html?network=197011&restore=4#signals). Both swimmers escape here. We picked the first brain because of the puzzle it presented.

**What this means for a simulation.** Testing an animal immediately after it spawns can give a misleading picture of the animal a player meets later. A fresh brain can rely on a temporary internal state. Keep the initial conditions in the experiment record, and test several lengths of prior experience.

## Where the clue came from

The two original tests differed in almost every detail of the swimmer’s early life. We went back to the [eight trained brains](swimming.md) and tried 256 new pond numbers apiece. Each number gives a returning predator the same appearance across two histories.

- **A short test.** Hold the swimmer at the center and give it one view of a biter and the sensation of a bite. Let the biter return after a brief pause.
- **A life in the pond.** Let the swimmer look for fruit, meet the biter and deal with the first injury under its own power. Wait for the second approach, 16 seconds into the simulation.

We made copies just before the return. Each copy kept its own world, biter, position and movement. We borrowed specific parts of the swimmer’s private state from its other life. The predator aimed for a second and then charged. We counted an escape if it missed. Each chase took at most 39 decisions.

### What could explain the difference?

Here are the escapes for the brain that started the puzzle, **A**. Read down either column. All 255 swimmers in that column faced the same set of returns in every row.

| What we borrowed from the other life | Short test | Life in the pond |
| --- | ---: | ---: |
| Nothing | **255** | **0** |
| Contact memories, including the injury | 255 | 0 |
| Energy and health | 195 | 21 |
| All four slow signals | **38** | **110** |
| Signals, energy and health together | 0 | 171 |
| Signal 1 alone | 255 | 0 |
| Signal 2 alone | 255 | 0 |
| Signal 3 alone | 255 | 0 |
| Signal 4 alone | **41** | **106** |
| Erase the bite memory instead | 0 | 0 |

The memory mattered. Removing it cost every escape in the short test. But both lives already had that memory. **Exchanging their contact records changed no outcomes.** Borrowing the four signals cost 217 escapes in the short test, a drop of 85.10 percentage points. Signal 4 alone cost 214. Carrying the signals in the other direction rescued 110 swimmers and left 145 still caught.

The two columns need different explanations. Energy and health also mattered, the swimmers approached the return from different positions, and the biter could aim differently. A single signal can reproduce much of the failure without explaining every difference between the two lives.

<details>
<summary>Check all eight brains and see the cases gained and lost</summary>

We wrote [the first plan](https://github.com/26medias/artificial-life/commit/f7ed199) after noticing A’s failure and exploring some earlier ponds. We separated A and the development brain Pip from six other training runs, B–G. Each cell below shows escapes with the swimmer’s own four signals → escapes with the other life’s signals. The last columns count changes in the pond, where both losses and gains were possible.

| Brain | Eligible pairs | Short test | Pond | Escapes lost in pond | Escapes gained in pond |
| --- | ---: | ---: | ---: | ---: | ---: |
| Pip · 197011 | 255 | 255 → 255 | 216 → 204 | 23 | 11 |
| A · 197017 | 255 | 255 → 38 | 0 → 110 | 0 | 110 |
| B · 197029 | 256 | 256 → 256 | 179 → 181 | 6 | 8 |
| C · 197037 | 256 | 256 → 256 | 227 → 225 | 2 | 0 |
| D · 197049 | 256 | 256 → 256 | 178 → 183 | 1 | 6 |
| E · 197061 | 256 | 256 → 256 | 189 → 190 | 1 | 2 |
| F · 197071 | 256 | 256 → 256 | 179 → 180 | 6 | 7 |
| G · 197079 | 256 | 256 → 256 | 130 → 76 | 56 | 2 |

Our primary comparison for B–G was the short test. With all 1,536 escapes in both conditions, the average difference was **zero**. All six were tied. Even the 95% interval from resampling these six brains is zero to zero. This is a [ceiling effect](../GLOSSARY.md#numbers). The number of escapes has no room to show an improvement. Six networks leave plenty of uncertainty about a new network or a harder chase.

In the reverse direction the mean difference for B–G was 3.06 percentage points in favor of their own signals, with a descriptive 95% interval from −1.04 to 10.35. The average depends heavily on G. Both intervals use 32,768 resamples of whole training runs, keeping the ponds fixed. Exchanging contact records changed no escape outcome for any of the eight brains in either setting.

Of 2,048 pairs, two failed the planned requirement of a matching bite record on return. In pond 43124, both Pip and A ate after the bite. The fruit and biter looked similar enough for the later meal to replace the injury record. We excluded that pair from both histories for those two networks. The [paired counts](../results/second-chances/paired.csv) include escapes by both copies and by neither for every comparison. Column `a` keeps the original state and `b` applies the change.

</details>

## Was the warning too old?

Now the question was why the signals differed. One possibility was the length of time since the injury. Another was how recently the whole brain had started. A newborn’s four signals all start at zero.

We wrote a [second plan](https://github.com/26medias/artificial-life/commit/3572ee0) after seeing A’s exchange results and trying one longer wait in pond 87. We tested another 256 new ponds for each brain, including every swimmer. We kept the body still at 65% energy and health during preparation. An ordinary start gives the brain eight decisions, one with the biter in view and seven with an empty view. Injury feedback comes on the first empty view.

We added 48 empty decisions, the equivalent of four seconds at 12 decisions per second. Only the brain advanced. The simulation clock stayed fixed. The [test code](../tools/quiet_returns.cjs) checked that at release the **entire simulation state** matched across starts once we set aside the four concentrations. This includes the contact record, recent images, internal observations, body and predator.

| Start for A | Mean signal 4 at release | Mean first push away | Escapes out of 256 |
| --- | ---: | ---: | ---: |
| Quick start | 0.114 | 0.673 | 256 |
| Wait **before** the bite | 0.834 | 0.453 | 35 |
| Wait before, restore signal 4 | 0.114 | 0.479 | 256 |
| Wait **after** the bite | 0.834 | 0.451 | 35 |
| Wait after, restore signal 4 | 0.114 | 0.476 | 256 |

Waiting **before** the bite cost 221 escapes, or 86.33 percentage points. Waiting after it left the **same 35** swimmers safe. The age of the warning alone cannot explain this. Both times, restoring signal 4 just once before the chase recovered all 221 lost escapes.

The first push is how much of the first movement request points away from the biter. A value of 1 means full strength directly away. Restoring the signal brought that first push only partway back. Look at speed later in the chase to see how a small initial change can grow.

**Pip and all six other brains escaped every time in all five tests.** Their internal signals could still change. Pip’s fourth signal rose from 0.135 to 0.828 with the wait before the bite. This test exposed a weakness specific to A among the brains we tried.

## How one signal changes

On each decision the trained eye interprets four images. The brain combines this information with recalled touches and summarizes the view in 24 numbers. Two readings report recent food and injury, and two more report current energy and health. That makes a snapshot of 28 numbers.

The regulator sees three such snapshots plus its four previous concentrations. It has 88 inputs, 24 intermediate neurons and four outputs between zero and one. The outputs set how much of each signal to release. For signal 4 the [code](../docs/creature-brain.js) works like this, with the constants rounded.

```text
carried over = previous level × 0.96
added        = (1 − carried over) × 0.19 × release
new level    = carried over + added
```

The remaining space limits the amount added. The new level feeds the steering network and carries into the next decision. The first two signals can inhibit each other. Signal 4 has no such coupling in this design.

We programmed the storage, decay, release limits and interactions. [Training](risk.md) adjusted the network that chooses the release and the one that steers. A bite writes an association into this swimmer’s own memory during life. Network weights stay fixed throughout the test. We can say that one concentration affects this escape. What it represents is still unknown. A temporary effect of starting at zero is a plausible explanation. These trials cannot establish that the swimmer feels fear or learned a clock.

## Reproduce

[Exchange trials](../results/second-chances/trials.json.gz) · [Paired counts](../results/second-chances/paired.csv) · [Network averages](../results/second-chances/summary.json) · [Waiting trials](../results/second-chances/wait/trials.json.gz) · [First pushes and concentrations](../results/second-chances/wait/conditions.csv) · [Paired waiting counts](../results/second-chances/wait/summary.json)

Run the first command in the [creature kit](https://26medias.github.io/artificial-life/creature-kit.zip) or full checkout. The others use the full checkout, [Python environment](../README.md#reproduce) and Node 24.

```bash
node examples/second-chances.cjs 197017 87
node tools/quiet_returns.cjs 197017 87 1
python -m tools.second_chances_report --check
python -m tools.quiet_report --check
python -m tools.second_chances_report --replay --check
python -m tools.quiet_report --replay --check
```

The first pair of Python commands rebuilds the tables from saved data. The second pair runs the simulations again. We repeated both batches and checked every archived trial. The first batch has 40,920 chases across 2,046 eligible pairs in ponds 43001–43256. The second has 10,240 chases in ponds 44001–44256. In both archives a positive step means a miss by the predator, and a negative one marks a bite. Replaying a batch checks reproducibility on the same inputs. It adds no new trained brains.
