# What if the creature thinks it was moving a different way?

[Try it with Fern](https://26medias.github.io/artificial-life/returns.html) · [Original observation](sites.md#change-the-approach) · [Study 110 in the research log](README.md#110--can-incoming-motion-hide-a-learned-ability-to-respond-to-need) · [Test plan](heading-design.md) · [Glossary](../GLOSSARY.md)

Two copies of a creature arrive halfway between two places where they used to eat. The first needs the nutrient from the left. The other needs the one from the right. **Both go left.** Has this brain learned anything about hunger?

Now let both creatures approach from below. They turn in opposite directions. Each visits the place that used to supply what it needs.

![Two copies take the same route when arriving from the right. Both split up when arriving from below. They also split up on the original route if the brain gets just one movement reading from the second route.](../results/heading/approach.png)

The last column is the surprise. We kept the original path and changed a single reading at a single decision. When scoring its next move, each creature received the movement signal from the approach below. **That was enough to make them split up.**

These are recorded paths for brain 317106 in its first test, rotated to put the older site on the left. The arrow shows the last guided movement. The circles are for us. Both sites are empty and invisible. The free paths end at first contact. The [interactive version with Fern](https://26medias.github.io/artificial-life/returns.html) lets you change the approach for a different brain from the discovery study.

## Why run this test?

In the [original study](sites.md), five of eleven brains appeared to ignore hunger. Our test had always released the creature heading toward the first place it ate. A preference for going straight could look exactly like a preference for that place. We found the effect of approaching from the side after seeing those first results.

For this study we [wrote down a prediction](heading-design.md) and started again with **24 new brains**. We trained each one to keep two nutrient reserves topped up on an open plane with one source of each nutrient. It had four movement commands. Each body kept track of how those commands moved it and how far it had traveled since each meal. We supplied that bookkeeping. Training determined how the brain would use it.

## What happened when the approach changed?

We guided each creature through two meals. Four more guided steps brought it to the midpoint, two steps from either site. We set one reserve to 50% and the other to 87.5%, let go and recorded six moves. We repeated the test with the other reserve low and swapped which food came from which site. That way, continuing straight every time, or always visiting the earlier site, gives an equal number of right and wrong returns.

| How the creature arrived | Needed site first | Other first | Missed both | Both copies right |
| --- | ---: | ---: | ---: | ---: |
| Toward the older site | 74.89% | 25.08% | 0.03% | 49.77% |
| Toward the newer site | 75.62% | 24.37% | 0.01% | 51.24% |
| From the side | **90.49%** | **3.71%** | 5.80% | **83.26%** |

The last column asks a harder question. For the same body, path and meal history, did **both** versions reach the site corresponding to their own shortage? A creature that always goes straight can be right half the time on the first two routes. It can never pass this paired test.

We scored each brain by subtracting the percentage of wrong returns from the percentage of right ones. A miss or tie contributes zero. On average the score went from **50.53 points** with one site ahead to **86.78** with neither ahead. The planned difference was **+36.25 points** with a descriptive 95% interval of **23.35 to 49.07**. In 23 of 24 brains, arrival from the side improved the score.

![Comparison of individual brains. Six show no net preference with a site ahead. With a side approach all 24 show some preference for the needed site. One brain does worse.](../results/heading/heading.png)

Six brains always continued straight on their first move when a site lay ahead. All six reached that site every time. All six showed a positive score from the side. They varied enormously. On a side approach, brain 317111 went to the right place 94.29% of the time. Brain 317121 went to the right place 44.43% of the time and missed both places 55.52% of the time.

One brain, 317115, did worse from the side. Its score fell from 43.99 to 12.06. Substituting the side movement reading in an otherwise straight approach also hurt this brain. [See all 24 scores](../results/heading/scores.csv).

## Which part of the last step mattered?

Taking a detour changes several experiences. The brain may have learned more about how its body moves. Its internal state may also have changed. To isolate one influence, we intervened **after** the journey had updated those records. For the first free choice only, we changed what the network scoring the four possible moves received.

- **Command** means “did I just try this action?”
- **Movement** means “would this action take me in the direction I just felt myself moving?” The body uses its own estimate of how the action works.

We borrowed one or both inputs from the matching arrival on the other route. Everything else stayed with the original creature. From the second decision on it sensed the consequences of its own actions as usual.

| Input borrowed | Arrive with a site ahead, borrow from the side | Arrive from the side, borrow from straight ahead |
| --- | ---: | ---: |
| None, original score | 50.53 | 86.78 |
| Command only | 43.70 | 86.67 |
| Movement only | **86.44** | **42.96** |
| Both | 86.61 | 50.64 |

Changing only the movement reading gained **35.91 points [22.96, 48.82]** in one direction and lost **43.82 points [31.96, 55.17]** in the other. Changing only the command flag had quite different effects, −6.83 [−10.89, −3.20] and −0.11 [−0.38, 0.05]. Feeding each creature its own inputs back through the same code preserved every decision.

The change needn't steer the first step toward either target. With a site ahead, substituting the side movement reading made **fewer** first moves point toward the needed site, from 70.99% to 46.72%. But the proportion pointing toward the wrong site fell from 28.68% to 0.52%. The creature often took a step sideways and recovered.

<details>
<summary>First choices and destinations for all substitutions</summary>

“Ahead” averages the two straight arrivals. “Side” averages the two possible straight donors where applicable. “Repeat” counts choosing the last actual command. The next two columns count the first command toward either site, so repeat can overlap with them. The last two columns count the first site crossed at any time in six moves. Totals can fall short of 100% because the creature can move off the line or miss both sites.

| Arrival | Borrowed | Repeat | Aim at needed | Aim at other | Older first | Newer first | Both copies right |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Older ahead | None | 78.57% | 71.03% | 28.57% | 75.08% | 24.89% | 49.77% |
| Newer ahead | None | 78.80% | 70.95% | 28.80% | 25.62% | 74.37% | 51.24% |
| Ahead | Command | 90.27% | 59.72% | 40.27% | 49.54% | 50.43% | 43.67% |
| Ahead | Movement | 15.03% | 46.72% | 0.52% | 46.94% | 47.28% | 83.00% |
| Ahead | Both | 34.62% | 68.07% | 0.54% | 46.90% | 47.34% | 83.20% |
| Side | None | 30.57% | 68.90% | 0.52% | 46.91% | 47.29% | 83.26% |
| Side | Command | 51.68% | 47.86% | 0.46% | 46.94% | 47.22% | 83.11% |
| Side | Movement | 0% | 59.07% | 40.92% | 48.83% | 51.14% | 42.94% |
| Side | Both | 0.15% | 70.54% | 29.15% | 49.38% | 50.61% | 50.63% |

The [full measurements](../results/heading/evaluation/summary.json) include separate results for each donor, direction and training run.

</details>

### Could the outcome come from a hidden cue?

We hid the current reserves on every free move. Both copies made identical choices throughout and every brain scored zero. We separately erased the inputs that indicate which actions lead toward the recorded meal locations. Scores fell to −0.19 points with a site ahead and −0.15 from the side. From the side 92.10% of paths then missed both places.

This identifies one way that the design of a test can conceal what a trained system can do. It also gives us a practical check. **Try the same choice from another direction before concluding that a creature ignores an input.** The substituted movement may conflict with other signals. Close averages across two interventions do not make the interventions equivalent.

Next, [what happens when the animal chooses the route itself?](diversion.md) Removing information about the last step helps with a surprise and hurts on an ordinary journey.

## Scope and reproduction

Each training run had a new sensory network and a new movement network. For each we drew 512 situations with a seed 750,000 above its training seed. Two food assignments and two needs gave 49,152 free paths per approach, with the same disturbances and sampling draws in each comparison. The 24 independent training runs get equal weight. Intervals resample whole training runs 32,768 times with seed 887201. They are pointwise and describe this setup. This is a replication with the same codebase and team.

The [host](../alife/probes/approaches.py) supplies a noisy movement signal, local background chemistry, intake and internal reserves. It alone knows the positions used to evaluate arrivals. The [input substitution](../alife/analysis/incoming.py) recomputes a dot product with each of the recipient's own calibrated movement estimates. It checks that only the motor readout changes at release. Two implementations of the first crossing calculation agreed on all paths.

After [installing the research dependencies](../README.md#reproduce), check the files and rebuild the figures with these commands.

```bash
python -m unittest tests.test_incoming tests.test_heading
python -m alife.experiments.heading encoders --out results/heading/encoders --audit
python -m alife.experiments.heading policies --out results/heading/policies --audit
python -m alife.experiments.evaluate_heading --out results/heading/evaluation --audit
python -m tools.plot_heading
```

To repeat the computations use `--reproduce` in place of `--audit`. Add `--device cuda --graph` for policy training, the configuration used here. The encoders and evaluation run on CPU. For a fresh run omit the audit flag and output directories and pass `--root runs/heading/encoders` to policy training and evaluation, with `--policy-root runs/heading/policies` for evaluation.
