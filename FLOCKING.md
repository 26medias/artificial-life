# Fourteen swimmers, no leader

[Open the living group](https://26medias.github.io/artificial-life/flock.html) · [See both copies from the start](results/guide/flock.gif) · [Read the selection experiment](research/pressures.md) · [Run without graphics](examples/flock.cjs) · [Glossary](GLOSSARY.md#evolution)

Look at a crowd from a distance. It can be hard to tell the difference between a queue, a huddle and a flock. All three have some kind of order. In this experiment we ask whether the animals can **stay close, point the same way and keep going together** without anyone teaching them those three things.

## Try to break a flock

1. Let the group swim for a few seconds. The thin pale trails show where each swimmer just came from. A swimmer that crosses one edge appears at the opposite edge. The colors are for us. All fourteen have the same optical coating.
2. Choose **Scatter**. That changes each swimmer’s heading without moving anybody. How long does it take the group to recover? Try again with **Hide neighbors** turned on.
3. Choose **Compare two copies**. Both copies start exactly where you are now. One can see other swimmers. The other has those parts of the view blanked out. Watch the paths separate. You can drag the slider back to check the starting positions.
4. Close the comparison. Tap the water to introduce a hunter. It steers with a different neural network. Watch what happens when it approaches the edge of the group. Red flashes are tags. Swimmers stay alive in this browser test so a group cannot score better just by losing its stragglers.

Focus the water with Tab, use the arrow keys to move an aiming circle and press Enter to place the hunter. **Settings** lets you change the world number, brain, eyesight and speed. The address records the starting conditions. Live interventions apply to the current visit.

## Where did that behavior come from?

Imagine starting with many different sets of steering instructions. Each set steers a group in several worlds. Keep the sets under which the animals lived the longest, vary those instructions a little and try again. Here each set is a **neural network** with 50 adjustable numbers. This process happened before you opened the page.

Changing the training history restarts the same world with a different brain. Try these in any order.

| Earlier selection favored survival under… | What to watch for now |
| --- | --- |
| [Hunger](https://26medias.github.io/artificial-life/flock.html?pressure=starve) | The group can bunch up while facing every which way. Pressing on a patch can make food easier for the next swimmer to reach. |
| [Pursuit](https://26medias.github.io/artificial-life/flock.html?pressure=capture) | Many parallel trails can appear, with large gaps between swimmers. |
| [Both](https://26medias.github.io/artificial-life/flock.html?pressure=both) | Close groups can also travel in one direction. The effect varies considerably across brains. |

We supplied the bodies, a steady forward swimming speed, a turning limit, random disturbances, collision physics and how food becomes accessible. We also made a mirrored view reverse the direction of a turn. The network never received a reward for traveling together. No swimmer gets a list of neighbors, the average direction or a command to follow another animal.

This experiment selected **one brain for the whole group**. Individuals in the live group keep their weights. There is no learning from a personal bite like [Pip’s](POND.md), and there are no births. [Letting competing families reproduce](research/turnover.md) gave a different result.

## Follow a turn

Choose **One swimmer’s view** to follow the first animal. The yellow lines show light from other swimmers. The hunter reflects more light and appears on orange lines. Hidden surfaces still block the view behind them.

| Step | What happens | Python implementation |
| --- | --- | --- |
| Look and feel | A ring of 24 receptors samples the nearest visible surface, brightness and relative movement. The swimmer also feels the amount and accessibility of food nearby. | [SurfaceArray](alife/habitats/grazing.py) |
| Choose | Each direction contributes a push toward a left or right turn. A small network combines them into a request for the body. | [AngularPolicy](alife/neural/steering.py) |
| Move | All animals decide from the same instant. Each then applies its turn, advances and resolves overlaps with others. | [Movement](alife/habitats/pursuit.py) |
| Live with the result | Their new positions determine contact with the hunter and how they share food. The next view includes what other swimmers did. | [Contacts](alife/habitats/foraging.py) · [Surface](alife/spatial/cover.py) |

The [JavaScript simulator](docs/flock-world.js) runs these steps without graphics. The [camera and illustrations](docs/flock-view.js) only read snapshots. The pale dots on the ground show where swimmers have exposed food. They fade as those openings close or the food runs out.

## How often does it happen?

The opening brain, 175104, was chosen because the pattern is easy to see. For a wider check we ran all seven brains from the main comparison under each selection condition, leaving out the development run. Each faced **32 fresh starting worlds** numbered 50001 to 50032. No hunter was present. We allowed 96 steps to settle and scored the next 96. That gives 21,504 observed steps per row, with many observations from the same brains and journeys.

| Brain and view | Close | Aligned | Flocking steps | Fraction flocking |
| --- | ---: | ---: | ---: | ---: |
| Both pressures | 98.98% | 56.63% | 11,407 | **53.05%** |
| Same brains, other swimmers hidden | 9.72% | 0% | 0 | 0% |
| Same brains, apparent motion scrambled | 52.35% | 0.01% | 0 | 0% |
| Hunger alone | 99.81% | 0.06% | 0 | 0% |
| Pursuit alone | 0% | 100% | 0 | 0% |

For each swimmer, draw an arrow of length one in its direction of travel. Parallel arrows add up. Opposite arrows cancel. We require the length of the average arrow to exceed 0.90 now and 0.80 over the last 16 steps. The mean distance to a swimmer’s closest neighbor must also be below 0.35 on a square four units across. A pair of separate bands can pass these tests. The [original study](research/pressures.md#alignment-proximity-and-travel) also measured how often at least eleven swimmers formed a single connected group.

The original Python result was 53.65% under both pressures. This browser check reuses the same trained brains with new positions and movement noise. It checks the implementation on fresh journeys. The evidence for discovering coordinated movement is stronger than the evidence that flocking itself caused a survival benefit. In a separate comparison, brains trained from the start without sight of other swimmers survived about as long.

### Reproduce the browser check

From the full repository, with Node 24, the first command checks the opening group. The second prints the totals above and a breakdown for each brain.

```bash
node examples/flock.cjs
node examples/flock.cjs --compare
node --test tests/flock.test.cjs
```

[Saved counts by brain](results/guide/flock.json) · [Original steering networks](results/pressures/policies/) · [Reader’s glossary](GLOSSARY.md)

The [export script](tools/package_flock.py) copies the weights without retraining them. After [installing the Python framework](README.md#reproduce), use `python -m tools.package_flock --check` and `python -m unittest tests.test_flock`. The second check feeds the same bodies, terrain and disturbances to both implementations and compares sensory readings, turn contributions, movement and contact results on 12 sampled steps. Tiny numerical differences can change contact over a long journey, so we also report the browser results separately.
