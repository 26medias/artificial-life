# Will a hungry creature approach a visitor that hurt it?

[**Play the visitor**](https://26medias.github.io/artificial-life/vivarium.html?firefly=Pip) · [Research log](README.md#114--will-a-hungry-creature-approach-a-visitor-that-hurt-it) · [Test plan](firefly-design.md) · [Glossary](../GLOSSARY.md)

You’re a light in a pond. Last time a swimmer touched you, it got hurt. Now it’s hungry and you’re back. If it swims up to you again, did it forget the sting?

**At 65% energy, none of the previously stung swimmers reached the familiar light. At 22%, just over half did.** But there was a clue in the way they moved. Every single one that came back took longer than its twin that had been fed. A game that only tracks whether the animal comes close would miss that difference.

Try [brain A](https://26medias.github.io/artificial-life/vivarium.html?firefly=A&energy=22) and [brain B](https://26medias.github.io/artificial-life/vivarium.html?firefly=B&energy=22). Both trained to solve the same survival problem. One came back from every direction we tried at low energy. The other never reached the light after a sting. Change **Your return** to **New color** and see whether B still stays away.

![At low energy, six out of seven networks sometimes or always reached the light that stung them. Only three percent of the previously stung swimmers returned at 35% energy, and none at higher settings. Changing the light or hiding memory mostly erased the difference between a previous meal and a sting.](../results/firefly/firefly.png)

## How to isolate hunger

In [an earlier test](visitors.md), two visitors came toward the animal at once. The one that gave food usually made contact first. Was the swimmer attracted to it or fleeing the other one? This time the animal starts alone and has to do all the swimming.

1. **Give it a history.** Hold the animal still, show it a light at touching distance and deliver the sensory feedback of either a meal or a sting. The light disappears for seven decisions, with feedback on the first. Hold health and energy at 65% throughout. Each brain keeps its own changing internal signals and contact record.
2. **Change its need.** Start copies at five energy levels, always at 65% health. Return the stationary light 2.2 units away. Let the animal move freely for four seconds. A touch ends this visit. There’s no food, second injury or other target during the test.
3. **Test two other explanations.** Try a different light pattern that won’t match the stored one. Separately, keep the appearance and prevent the brain from looking up the record. The record and other internal signals remain in the animal.

Each network saw 256 appearances and 256 evenly spaced directions, paired one to one. All 30 conditions shared those starts. We used the [same eye, controller and body](../POND.md#inside-a-decision) as in the pond. No input told the animal what the visitor would do. These networks [trained on survival](risk.md) in a world where even dangerous surfaces provided food. We kept their weights fixed.

## What changed across training runs?

The [plan published before testing](firefly-design.md) specified the difference between the two energy levels after a sting, with the original light and memory available. Each column below counts **pairs of returns**. A pair uses the same brain, appearance, direction and past injury at both energy levels.

| Brain | Network | Reached only at 22% | Only at 65% | At both | At neither |
| --- | ---: | ---: | ---: | ---: | ---: |
| A | 197017 | 256 | 0 | 0 | 0 |
| B | 197029 | 0 | 0 | 0 | 256 |
| C | 197037 | 184 | 0 | 0 | 72 |
| D | 197049 | 256 | 0 | 0 | 0 |
| E | 197061 | 173 | 0 | 0 | 83 |
| F | 197071 | 45 | 0 | 0 | 211 |
| G | 197079 | 25 | 0 | 0 | 231 |
| **Seven follow-ups** | | **939** | **0** | **0** | **853** |
| Pip, pilot only | 197011 | 256 | 0 | 0 | 0 |

The mean change was **+52.40 percentage points** with a descriptive 95% interval from **+23.36 to +81.08**. We resampled the seven trained networks 32,768 times with replacement, keeping each network’s 256 pairs together. The width reflects how much separately trained brains differ. Pip helped choose the settings and is excluded from all estimates and plots. The interactive scene opens in pond 87, outside the measured sweep.

## Would they approach any light?

Each cell is the percentage of 1,792 visits ending in contact within four seconds. A gap is the meal rate minus the sting rate in percentage points, calculated before rounding.

| Return and previous contact | 22% energy | 35% | 50% | 65% | 85% |
| --- | ---: | ---: | ---: | ---: | ---: |
| Familiar, meal | 100.00 | 100.00 | 94.08 | 54.80 | 31.42 |
| Familiar, sting | 52.40 | 3.07 | 0.00 | 0.00 | 0.00 |
| **Familiar gap** | **47.60** | **96.93** | **94.08** | **54.80** | **31.42** |
| New color, meal | 99.72 | 60.44 | 14.29 | 14.29 | 0.00 |
| New color, sting | 99.83 | 60.32 | 14.29 | 14.29 | 0.00 |
| **New color gap** | **−0.11** | **0.11** | **0.00** | **0.00** | **0.00** |
| Recall hidden, meal | 99.61 | 62.05 | 14.29 | 14.29 | 0.00 |
| Recall hidden, sting | 99.61 | 61.72 | 14.29 | 14.29 | 0.00 |
| **Hidden gap** | **0.00** | **0.33** | **0.00** | **0.00** | **0.00** |

At low energy, almost every swimmer reached an unfamiliar light. A general tendency to approach things when hungry could explain many returns. A remembered injury still reduced contact by almost half. Both controls nearly eliminated the gap between feeding and stinging.

### Which way did they go in the first second?

A miss could mean swimming away, staying put or running out of time. Here we measure how much closer the animal got in one second, before even the fastest possible arrival. Negative numbers mean the animal ended up farther away. These are mean changes in pond units across **all** starts.

| Return and previous contact | 22% energy | 35% | 50% | 65% | 85% |
| --- | ---: | ---: | ---: | ---: | ---: |
| Familiar, meal | 0.577 | 0.553 | 0.414 | 0.268 | 0.121 |
| Familiar, sting | −0.020 | −0.187 | −0.500 | −0.633 | −0.674 |
| New color, meal | 0.342 | 0.272 | −0.011 | −0.329 | −0.496 |
| New color, sting | 0.341 | 0.270 | −0.017 | −0.332 | −0.494 |
| Recall hidden, meal | 0.342 | 0.275 | −0.009 | −0.327 | −0.494 |
| Recall hidden, sting | 0.341 | 0.272 | −0.015 | −0.330 | −0.492 |

## The extra time it took to come back

**We checked arrival times after seeing the results.** This is an exploratory observation. At 22% energy, we compared the swimmers with both histories whenever both reached the light. The eye, starting body and location matched. Only the earlier feedback differed.

![When two swimmers reached the same familiar light, all 939 previously fed swimmers arrived first. When the light changed color or the memories were hidden, most pairs arrived at the same time.](../results/firefly/delay.png)

| Return | Both arrived | Fed swimmer first | Same step | Stung swimmer first |
| --- | ---: | ---: | ---: | ---: |
| Familiar light | 939 | 939 | 0 | 0 |
| New color | 1,786 | 77 | 1,614 | 95 |
| Recall hidden | 1,782 | 75 | 1,580 | 127 |

For the familiar light the median delay was ten decisions, about **0.83 seconds**. In 314 of these 939 pairs the stung swimmer was farther from the light after one second than at the start, then came back. This calculation omits the 853 familiar pairs in which the stung swimmer never reached the light. Each comparison selects different pairs.

What caused that delay? Swimming speed, time spent turning, a changing internal signal and continuing energy use could all matter. Four seconds is a short window. We have evidence that an earlier injury affected movement, even in animals that made contact again. We can’t tell from an approach whether an animal feels safe, understands a person’s motives or has learned to trust them.

## Repeat the experiment

The [host](../docs/firefly-world.js) runs both in a browser and in Node 24. The [trial script](../examples/firefly.cjs) emits one file per network. For one direction and one brain, run `node examples/firefly.cjs 197017 1`. Each pair of values gives the first contact step (zero means no contact) and the change in distance after one second. There are twelve decisions per second.

With the [Python environment and plotting dependencies](../README.md#reproduce) installed, run the whole comparison from the project root.

```bash
d=runs/firefly
mkdir -p "$d/returns"
for n in 197011 197017 197029 197037 197049 197061 197071 197079; do
    node examples/firefly.cjs "$n" 256 > "$d/returns/$n.json"
done
python -m tools.firefly_report --out "$d"
python -m tools.plot_firefly --root "$d"
diff -r results/firefly/returns "$d/returns"
```

Two complete runs on Node 24.22.2 produced identical files for all 61,440 visits, including the development brain. Those repetitions check the implementation and add no independent evidence.

[Raw visits](../results/firefly/returns/) · [Rates and displacements by brain](../results/firefly/results.csv) · [Summary and paired counts](../results/firefly/summary.json) · [Analysis](../tools/firefly_report.py) · [Sensor and state checks](../tests/firefly.test.cjs)
