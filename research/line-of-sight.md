# Can a neighbor change a response without blocking the view?

[**Move Moss yourself →**](https://26medias.github.io/artificial-life/vivarium.html?eye=0) · [How the eye works](../POND.md#what-can-this-swimmer-see) · [Glossary](../GLOSSARY.md#senses) · [Study plan](line-of-sight-design.md) · [Research log](README.md)

The biter is about to charge. Pip remembers the last bite. Another swimmer, Moss, moves out of the way. The jaws are in plain sight. **Why would Pip steer toward them?**

<a href="https://26medias.github.io/artificial-life/vivarium.html?eye=4">
  <picture>
    <source media="(max-width: 680px)" srcset="../results/guide/narrow/sight.png">
    <img src="../results/guide/sight.png" alt="Moss moves a little aside and Pip requests a push toward the biter. Farther aside, the same three directions see the biter, yet Pip asks to move away.">
  </picture>
</a>

The answer begins with the rest of the picture. The red lines reach **exactly the same three parts of the eye** in both views. Watch the blue lines. Those are readings from Moss. Change where those readings fall and the brain can change how much weight it gives the red ones. The gold arrow shows the brain’s request. Pip’s nose still points left in both pictures. A swimmer takes time to turn.

That example is real and deliberately selected. We wanted to find out whether the same trick would work on other brains. We predicted a bigger reaction to the biter when the two animals were farther apart in the eye. **That prediction didn’t hold up across brains.** An animal moving nearby could still change the response substantially. The direction of the change depended on the network.

## Watch one decision

1. [Start with Moss directly in front](https://26medias.github.io/artificial-life/vivarium.html?eye=0). Choose **Take the biter away**. Nothing about the current image changes. It was completely hidden.
2. Choose **A little aside**. Pip sees the biter. The steering network assigns 4% of its attention to those three directions. Take away the biter and the request turns 12°.
3. Choose **Farther aside**. The same three directions get 67%. Take away the biter now and the request turns 50°.

Attention is a weight inside the network. A reading can also influence earlier calculations, including the interpretation of nearby light. To measure the whole effect of the biter we run the decision twice. We remove its surface from the current scene in the second run and let the eye look again. The brain keeps everything it saw earlier, even if the biter is now hidden.

[Try a different moment](https://26medias.github.io/artificial-life/vivarium.html?still=1). Choose **Pip’s view** and take the fruit away. The request falls from about 70% of full strength to almost zero. You can close the view, play in the pond and inspect your own encounters.

## Keep the threat equally visible

The example came from a freely swimming animal 17 seconds into pond 87. We tried multiple angles before choosing what to illustrate. We [recorded the plan](https://github.com/26medias/artificial-life/commit/ade7db8) before measuring 256 new ponds per brain. We kept Pip separate from the other seven training runs.

To control what reached the eye, we held the new animals at the center of a pool. Each had [four seconds of quiet](second-chances.md), one brief encounter with the sensation of a bite and a pause. We tested the **first sight of the returning biter**. In the illustration it had already spent a second aiming. These are different tests.

Each copy kept the same body, warning, energy, health, internal signals and last three images. We placed a neighbor 1.4 units away, at two angles on either side of the biter. Moving around the swimmer kept the neighbor’s apparent size the same. The angles span exactly four or twelve of the eye’s 64 directions.

- The biter shone on exactly the same receptors as when it was alone. **All six measurements on each matched exactly.**
- The neighbor supplied the same readings shifted around the eye. We checked both sides and all eight brains.
- Directly in front, the neighbor blocked the entire biter. Removing the biter left the picture and movement request unchanged for every brain in every pond.

These checks passed for all 2,048 starts. We dropped none. The host knows which surface supplied each reading. The steering network sees only the sensory measurements and the animal’s private state.

## A movement away from danger can have another cause

Look at the row where the neighbor completely hides the biter. The animal still asks to move away on average. Even if we take the biter out of that picture altogether, we get exactly the same push. A person watching the animal could easily credit the wrong cue.

| Where is the neighbor? | Change when we remove the biter | Push away with biter | Push away without biter | Attention on the biter |
| --- | ---: | ---: | ---: | ---: |
| No neighbor | 0.755 | 0.736 | 0.000 | 100% |
| Directly in front | 0.000 | 0.402 | 0.402 | 0% |
| 22.5° aside | 0.222 | 0.516 | 0.371 | 24.5% |
| 67.5° aside | 0.202 | 0.329 | 0.154 | 18.8% |

These are means over seven brains, each tested in the same 256 new ponds. We averaged the two sides in each pond. The first column of numbers measures how far the tip of the requested movement arrow moves when we remove the biter. Zero means identical requests. Two means full strength in opposite directions. This includes sideways turns. The next two columns measure just the part of the push aimed away from the biter’s position, from −1 toward it to +1 away.

Having a fully visible neighbor in the same picture reduced the biter’s effect compared with showing it alone **in every one of the seven brains at both angles**. This was an additional comparison. The planned test of the two angles against each other was less clear.

## Different brains tell different stories

| Brain | Change at 22.5° | Change at 67.5° | Wider minus narrower | Toward → away | Away → toward |
| --- | ---: | ---: | ---: | ---: | ---: |
| A · 197017 | 0.309 | 0.150 | −0.159 | 15 | 150 |
| B · 197029 | 0.215 | 0.117 | −0.098 | 233 | 0 |
| C · 197037 | 0.143 | 0.273 | +0.130 | 0 | 0 |
| D · 197049 | 0.118 | 0.167 | +0.048 | 0 | 0 |
| E · 197061 | 0.183 | 0.287 | +0.103 | 0 | 0 |
| F · 197071 | 0.209 | 0.267 | +0.058 | 0 | 0 |
| G · 197079 | 0.373 | 0.156 | −0.217 | 0 | 14 |
| Pip · 197011, shown separately | 0.236 | 0.286 | +0.050 | 0 | 0 |

The first two columns give the size of the response to removing the biter. Four of seven brains showed a larger change at the wider angle. Three showed a smaller one. The mean difference was **−0.019**, with a descriptive 95% interval from **−0.115 to +0.070**. We resampled whole brains 32,768 times and kept the tested ponds fixed. The numbers are rounded separately.

The last two columns ask a different question. With the biter present, how often did moving the neighbor from the narrow to the wide angle reverse the sign of the request along the line to the biter? There were 512 comparisons per brain, two sides of each pond. Of the 3,584 comparisons in A–G, **248 went from toward to away** and **164 went the other way**. B accounted for 233 of the first kind. A accounted for 150 of the second. Pip never switched here, even though it did in our later, moving illustration.

## What can we conclude?

A view of danger can matter far less when something else is visible, even when every reading from the threat is preserved. Here the brain’s response to a surface depends on the rest of the scene. A rule that tests only whether the predator is visible would miss that dependence.

The brain never received a social label. We did not test whether the same effect would occur with a different surface, nor whether an animal could use another as cover. We measured a movement request at one instant. A moving neighbor could steer, block the view again, bump into the animal or intercept the charge. Whether any of this changes who gets bitten requires following the chase.

## What happens next?

[Let both animals move](https://26medias.github.io/artificial-life/vivarium.html?chase=12). Pip’s first request is the same in two copies of pond 87. Give only the newcomer a warning and Pip goes from escaping to getting bitten. The [next experiment](two-swimmers.md) follows both animals through contact.

## Reproduce

[Individual trials](../results/line-of-sight/trials.json.gz) · [Per-network results](../results/line-of-sight/networks.csv) · [Summary](../results/line-of-sight/summary.json) · [Eye and steering inspection](../docs/pond-sight.js) · [Measurement code](../tools/line_of_sight.cjs)

The first command runs the illustrated example with Node 24 in the [creature kit](https://26medias.github.io/artificial-life/creature-kit.zip) or the full checkout. Use the [Python environment](../README.md#reproduce) and full checkout for the others.

```bash
node examples/sight.cjs
node tools/line_of_sight.cjs 197029 45001 1
python -m tools.line_of_sight_report --check
python -m tools.line_of_sight_report --replay --check
```

The Python commands check the saved analysis and repeat the 24,576 decisions from scratch. We reran the 2,048 starts with six arrangements and two views each and verified every stored measurement. Each compressed row stores the pond number, the biter and centered neighbor’s receptor indices and six arrays. Each array holds the outward and sideways parts of the request with the biter, then without it, followed by the biter’s share of steering attention. Negative and positive offsets use the same side for each pair. The example and the table both report positive for movement **away** from the biter.
