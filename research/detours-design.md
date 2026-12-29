# Can a reliable detour hide a one-sided habit?

[Research log](README.md#117--can-a-reliable-detour-hide-a-one-sided-habit) · [What a body can sense](../GLOSSARY.md#senses) · [Why routes can fool us](tiles.md)

Imagine smelling a fallen berry through a pile of logs. The opening is behind you. To eat, you have to turn away from the smell, walk round the end of the pile and come back on the outside.

A creature that does this every time could look as though it understood the layout. What if it simply turns the same way each time it touches wood?

## Two pilots

We developed the task with two steering networks, 350101 and 350102. On 512 new pockets with unusually long sides (seed 350901), both found every meal. Extending just one side well beyond reach made one network fail on every test. Extending the other side reversed the result. Swapping the two feeler readings often left performance high. We will keep these development runs separate.

## What the animal gets

A top-down walker has a fixed square footprint, two chemical receptors on the ends of its feelers, one at the center and a sense of physical contact. The field is the sum of each emitter’s strength divided by one plus squared distance. Air crosses wood. The walker receives six readings.

- The concentration at its center and two local contrasts. Each contrast is `4 × (tip − center) / (tip + center + 0.000001)`.
- Whether each feeler segment touches wood and whether the last attempted step was blocked.

A feeler reaches 0.41 ahead and 0.27 to the side. The network sees no map, heading, coordinates, object names, distance to food, obstacle side, trial type or remaining time. A single unit-strength source coincides with one edible berry in these tests.

Four recurrent units receive the six readings and the previous four values. A single output reads the new four values. All five use a weighted sum, bias and hyperbolic tangent. That gives 49 adjustable numbers. Initial memory is zero. The output requests a signed fraction of the maximum 0.48 radian turn. Turn first, then attempt a step of 0.12. If the swept footprint touches a barrier, the body turns in place. It cannot slide along the barrier. The body’s half-width is 0.115. A meal requires the center to finish a step within 0.265 of the berry.

After 120 attempts the reserve runs out. Reaching food on step `t` scores `1 − 0.5 × (t − 1) / 120`. Missing it scores zero. No credit for progress, turns, sensing, retreat or wall contact. The circuit can change its state within a trial. Its connections change only in offline search.

## How to train

Use 24 fresh seeds, 351001 through 351024. For each seed search twice, once with a mixture of 16 open fields, 16 straight barriers and 16 three-sided pockets per round and once with 48 open fields. The second run uses the same starting positions, headings, food, population size, search draws and scoring rule with all barriers moved out of reach. Use the same three blocks of 16 layouts in both runs.

Start independent normal distributions centered at zero with standard deviation 1.25 for each connection and bias. Try 256 circuits on the same 48 fresh fields each round, including the current center in slot zero. Move each mean and standard deviation 48% of the way toward those of the 24 best candidates. Use a minimum standard deviation of 0.09. After 100 rounds evaluate the center, regardless of training success. Use the project’s CPU random streams to sample candidates and layouts. Layout seeds are `10000 × training seed + 4 × round + block` with rounds and blocks starting at zero. Run batched movement on the GPU and evaluate saved policies on the CPU in double precision.

## How to make the two paths disagree

In field coordinates the animal starts at the origin with a random heading. The berry is to the right, 2.5 to 3.9 along the horizontal axis and within 0.64 of center vertically. A vertical wall lies between them, 1.03 to 1.58 from the start. The two horizontal pieces extend to the left of the start by 0.35 to 0.87. The half-distance between their center lines varies from 0.91 to 1.44. Their vertical midpoint lies within 0.21 of center. All pieces have half-thickness 0.092 to 0.158. The start is inside the pocket with the opening behind it. All ranges use independent uniform draws.

1. **Identify a preferred side before the test.** Use 256 ordinary pockets from seed 352001. Count the successful trips around the upper and lower side for each circuit. Record which side the animal is on when it first passes the center line of the front wall horizontally. Screen y increases downwards. Resolve a tie as upper and report ties.
2. **Test the prediction.** Use 512 fresh fields from seed 352101. In paired copies, extend the upper or lower horizontal piece seven units farther left, leaving the rest of the wood and the entire scent field alone. The longer route exceeds the travel budget of 14.4. The other remains open. The difference is initially outside the animal’s reach.
3. **Primary comparison.** For each mixture-trained circuit subtract the fraction reaching food with only its other route short from the fraction when its previously preferred route is short. We predict a positive difference. Include all 24 circuits. Report the individual differences and mean in percentage points, and a descriptive 95% interval across 32,768 resamples of whole circuits (NumPy seed 117095). This interval conditions on the test fields.

## Checks on the explanation

On the same fields compare open ground, the vertical wall, ordinary pockets, deeper pockets (both pieces 1.15 longer), a corner with one short horizontal piece, and both extensions together. No creature can reach a meal by walking around two seven-unit extensions. Any such arrival would invalidate the geometry. Compare circuits trained with and without obstacles.

In deeper pockets separately hide all touch, either form of touch alone, all smell or the previous recurrent state. Also exchange the left and right signals for one sense at a time. Keep physical collisions, the pace and energy cost unchanged. Show how often a trip includes a step that increases the distance to the food and how much time successful detours take. Check paths against a separate segment intersection calculation.

The length change can be sensed only when a feeler reaches the changed area or the body attempts a different move. A failed detour could reflect the cost of finding out too late, so this test cannot by itself rule out planning. Success requires no general ability to find paths on maps. An accurate side prediction would show how an effective local solution can have a very specific weakness.
