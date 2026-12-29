# When does a bite memory matter?

[Try the chase](https://26medias.github.io/artificial-life/brain.html) · [Freeze one decision](https://26medias.github.io/artificial-life/brain.html#measurements) · [Research log](README.md#113--when-does-a-bite-memory-matter) · [Plan](timing-design.md) · [Glossary](../GLOSSARY.md)

A swimmer gets bitten. When the biter returns, it spends one second aiming before it charges. We made the old bite memory unreadable for one second. **When we hid it during aiming, 50.8% escaped on average. When we hid it just as the charge began, 34.2% escaped.**

Both copies still had the memory. We changed when the brain could use it. Six of seven trained brains showed a difference in the same direction. One never escaped, even with full access to the warning.

[![Left, escape rates averaged over seven trained brains. Continuous access gave 58.6% escapes and no access gave 24.9%. Right, six positive differences and one tie for an early versus late interruption. Pip’s difference is much larger.](../results/timing/timing.png)](https://26medias.github.io/artificial-life/brain.html?use=rush)

## Why look beyond the first turn?

[Step inside Pip’s brain](https://26medias.github.io/artificial-life/brain.html?step=1#measurements). On the very first decision, both copies ask to swim left. The requests differ by less than a degree, though the one with the memory is stronger. When we [freeze the moment the biter charges](https://26medias.github.io/artificial-life/brain.html?step=13#measurements), the two steering requests are about 150° apart. Pip’s body can turn only about 25° per stroke. A memory that returns a few decisions late might leave too little time to get away.

The frozen comparison gives both brains the exact same sight, energy, health and recent history at each chosen instant. The chase lets changes accumulate. Once the two swimmers take different paths, they see different things. During aiming, their paths can even change the direction in which the biter ends up charging.

We noticed the timing effect while making this diagram. **Pip is an unusually strong example.** We kept this brain out of our main estimate, [published our prediction](https://github.com/26medias/artificial-life/commit/446cf54) and tested seven other trained brains in 256 new ponds apiece.

## What we changed

Each swimmer lived through the same opening schedule. Appearances, approach angles and later fruit positions could differ between ponds. We paused at the second approach and made six copies of each eligible world. The eye takes one picture and the body gets one movement request every twelfth of a second.

| Access to the warning | Decisions when Pip can use it | Mean escape rate, seven brains |
| --- | --- | ---: |
| Always | All | 58.63% |
| [Hidden while the biter aims](https://26medias.github.io/artificial-life/brain.html?use=rush) | 13 onward | **50.82%** |
| [Hidden as the charge starts](https://26medias.github.io/artificial-life/brain.html?use=gap) | 1–12 and 25 onward | **34.24%** |
| [Only while the biter aims](https://26medias.github.io/artificial-life/brain.html?use=aim) | 1–12 | 26.26% |
| [Only for the first decision](https://26medias.github.io/artificial-life/brain.html?use=first) | 1 | 25.70% |
| [Never](https://26medias.github.io/artificial-life/brain.html?use=never) | None | 24.92% |

The planned difference was **16.58 percentage points**. A descriptive 95% interval from resampling the seven training runs was **5.70 to 32.03 points**. Each run gets equal weight. The interval reflects variation across these trained brains on this fixed set of ponds. Seven brains give us limited precision.

Always having access gave 33.71 points more escapes than never having it, and 32.37 more than having it only while the biter aimed. Just one look at the warning gave nearly the same average as never seeing it. In this setting a single early warning usually failed to replace continued access.

## Did the same copy always win?

No. Each row compares identical starting states within one trained brain. The first two columns of counts show where changing the timing reversed the outcome. “Early” and “late” refer to **when the warning was hidden**.

| Trained brain | Escaped only with early interruption | Escaped only with late interruption | Both escaped | Both bitten | Advantage of early interruption |
| --- | ---: | ---: | ---: | ---: | ---: |
| 197017 | 0 | 0 | 0 | 254 | 0.00 points |
| 197029 | 37 | 4 | 126 | 89 | +12.89 |
| 197037 | 14 | 0 | 222 | 20 | +5.47 |
| 197049 | 21 | 5 | 154 | 75 | +6.27 |
| 197061 | 153 | 0 | 6 | 97 | +59.77 |
| 197071 | 48 | 23 | 62 | 123 | +9.77 |
| 197079 | 60 | 4 | 7 | 185 | +21.88 |
| Pip, separate | 229 | 0 | 0 | 25 | +90.16 |

For brain 197071, a late interruption actually saved 23 swimmers that were caught with the early interruption. In contrast, 197061 accounted for a large part of the average effect. Testing only the brain in the illustration would have badly overstated the typical difference.

### What happened in the five excluded cases?

Five of the 2,048 combinations of brain and pond had no matching warning when the biter returned. They had all been bitten. Then they ate fruit whose light pattern resembled the biter’s closely enough to replace the injury record with a meal record. This happened in ponds 41104 and 41193 for Pip and brain 197017, and in 41104 for brain 197049.

The [memory code](../docs/creature-brain.js) treats normalized patterns with a similarity of at least 0.9 as the same key. Here the values were 0.923 and 0.953. A later meal could therefore change what was recalled even without any decay. These cases were excluded by the rule in the plan, before looking at the second chase.

<details>
<summary>All six counts and the first steering requests for every brain</summary>

Each count is the number that escaped. The final two columns show the scheduled 12-decision interruptions.

| Brain | Eligible | Always | Never | First only | Aim only | Hidden during aim | Hidden during early charge |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 197017 | 254 | 0 | 0 | 0 | 0 | 0 | 0 |
| 197029 | 256 | 174 | 0 | 0 | 0 | 163 | 130 |
| 197037 | 256 | 232 | 173 | 188 | 221 | 236 | 222 |
| 197049 | 255 | 177 | 155 | 154 | 158 | 175 | 159 |
| 197061 | 256 | 184 | 0 | 0 | 0 | 159 | 6 |
| 197071 | 256 | 168 | 110 | 106 | 82 | 110 | 85 |
| 197079 | 256 | 115 | 8 | 12 | 9 | 67 | 11 |
| Pip, 197011 | 254 | 226 | 0 | 0 | 0 | 229 | 0 |

The first steering request blends eight directions and a rest output. Its length is between 0 and 1. We compare the first request with the warning against that same decision without the warning. For angles only, we omit cases where either request is too small to turn the body.

| Brain | Median change in request length | Median unsigned difference in aim | Angles measured |
| --- | ---: | ---: | ---: |
| 197017 | +0.156 | 176.07° | 254 |
| 197029 | +0.557 | 3.50° | 247 |
| 197037 | +0.106 | 4.91° | 256 |
| 197049 | +0.141 | 4.31° | 255 |
| 197061 | +0.264 | 0.65° | 256 |
| 197071 | +0.216 | 0.88° | 256 |
| 197079 | +0.357 | 177.21° | 256 |
| Pip, 197011 | +0.414 | 4.65° | 254 |

A large change in initial aim alone tells us little about escape. Brain 197017 often reversed its request and still got caught. Brain 197061 had the smallest median change in initial aim and the largest timing effect of the seven.

</details>

## What this can tell us

We trained the movement networks earlier in [other worlds](risk.md). Each swimmer acquired its own warning through contact. We designed the way contacts are stored, the temporary interruption, the body and the biter’s pursuit. The controller never receives the timer or the name of a threat.

The charge brings the biter closer. Motion in the eye changes, and less time remains for a turn. A bite can also end a late interruption before its scheduled end. The test tells us **when access helped in this chase**. It doesn’t separate those reasons, establish a universal critical second, measure a feeling of fear or test whether a different body would get away.

## Reproduce

With Node 24 and Python with NumPy and Matplotlib, run from the repository root. The first command prints the single illustrated example. The loop runs all eight networks and can take several minutes.

```bash
node examples/timing.cjs
mkdir -p runs/timing/raw
for brain in 197011 197017 197029 197037 197049 197061 197071 197079
do
  node examples/timing.cjs "$brain" 41001 256 > "runs/timing/raw/$brain.json"
done
python -m tools.timing_report --sources runs/timing/raw/*.json --out runs/timing
python -m tools.plot_timing --root runs/timing
```

[Every encounter](../results/timing/encounters.csv) · [Summary](../results/timing/summary.json) · [Interruption code](../docs/pond-decision.js) · [Tests](../tests/pond-decision.test.cjs)

The [Node program](../examples/timing.cjs) uses a positive decision number for a miss and a negative one for a bite. The CSV separates the outcome and decision number into two columns per condition. The biter can reach a bank before the 39th decision. The final four columns are the first steering requests with and without access to the warning. To recompute the summary from the saved CSV, run `python -m tools.timing_report`. We resampled whole networks 32,768 times using generator seed 113095.

We ran all eight batches twice. Every result matched. For each eligible return, deleting the entry and leaving it unreadable throughout gave the same first request, outcome and final decision number.
