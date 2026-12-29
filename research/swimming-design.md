# Does a better training score make a warning more useful?

[How a creature works](../README.md#how-a-creature-works) · [Original training task](risk.md) · [Definitions](../GLOSSARY.md)

A swimmer remembers a bite and escapes. Did it learn to use that warning? A swimmer that flees everything could also escape. We can recover the same network at different points in its training, give each version a fresh body and let the same predator return twice, once with the warning in memory and once with the entry removed.

## What we already know

The [eye](looming.md) learned to predict touch and reconstruct what it saw. We held it fixed while training the rest of the brain to [survive among moving discs](risk-design.md). Every disc fed the body. Some also caused injury. The original pilot used 400 updates. Seeing room for improvement on the survival task, we extended training to 1,200.

The pond changes the body, its optics, the way it swims and the dangers it faces. A biter can hurt without feeding. We've already studied [the final networks in the pond](timing.md). This test asks when a difference between remembering and forgetting appears, and whether more training reliably increases that difference.

The original training runs and their final scores are public. We are recovering intermediate networks on the same RTX 3080. This plan precedes evaluation of the seven follow-up networks in the new test. The connection values and results from completed training are fixed.

## Pilot

Pip, network 197011, is for development only. In ponds 87–118, the untrained steering network never escaped, with or without a warning. With 100 updates it escaped 32 times with the warning and five without. At 200 both copies escaped in all 32 ponds. At 1,100 the warning made the difference in all 32. At 1,200 it made the difference in ten. The average first request to move away changed even at stages where no escapes changed.

That makes a simple rising score look unlikely for Pip. The original 400 and 1,200 update marks provide two natural points for a comparison in the other seven networks. We will report either direction and all intervening stages.

## Give each animal the same experience

Use the buffered networks from the original seven follow-ups, with seeds 197017, 197029, 197037, 197049, 197061, 197071 and 197079. Record their actual steering and regulation connections at initialization and every 100 updates through 1,200. In each training update 128 bodies live for up to 64 decisions. Require exact agreement with all 48 original training reports and all final parameters. Repeat the capture, including the intermediate connections. Training survival here means mean steps alive over the 25 updates ending at each mark, excluding a fatal step. Step zero has no training score.

Use 256 new ponds, 42001 through 42256, for every network and stage, including Pip in separate tables. Each pond assigns a fresh optical pattern to the biter and sets the return direction. No selection on what happened to the swimmer. These differ from the opening in the [live pond](../POND.md).

1. Hold a fresh adult in the center facing right at 65% energy and health, with an empty memory. Give it a single view of the biter touching it from the right. Deliver the surface reading and the bodily signal of an injury. Allow seven decisions with no other object visible starting with that signal. The neural state updates, the swimmer does not move and the body readings stay fixed.
2. Bring back the biter using the pond's usual attack placement. It tries to start 2.7 units away, checking other directions when close to the bank. The biter aims for 12 decisions before charging. Give the animal free movement using the ordinary [pond physics](../docs/pond-world.js). No other animal or food appears.
3. Run two copies from the instant of return. Remove only the recorded touch from the second copy before its first decision. Hold its other internal signals fixed at their own values at that instant, then let them develop normally. The biter can end up aiming in different directions. Stop at a bite or a miss, within 39 decisions.

## What we will measure

Count an escape as one and a bite as zero. Average the paired difference **keep minus erase** over the 256 approaches for each network at each stage. An escape for both contributes zero. This quantity measures the value of this memory entry for this task. It can be zero even if the two animals move differently.

The **primary comparison** is that difference at 1,200 updates minus that at 400, in percentage points. Average the seven paired changes with equal weights. Report all seven changes and a descriptive 95% interval from 32,768 bootstrap samples of whole network histories with replacement, NumPy default generator seed 363019. The test ponds are fixed. Report the change in training survival over those same marks alongside it.

For context show both escape rates, the four possible paired outcomes, and first steering at every stage, including zero. Before the body turns, project each first movement request onto the direction directly away from the biter. A positive value points away. Subtract the erased copy's projection from the intact one. An animal can dodge sideways or change its mind later. This is a check on a motor response, separate from the outcome.

Look for cases where a higher training score is accompanied by a smaller contribution from the memory. Report differences between adjacent stages with training scores and distinguish cases in which the erased copy improves from cases where the intact copy gets worse. These are descriptive comparisons sharing the same networks. Keep individual examples and any further investigations separate from the main test.

This is a test of transfer from one training environment to another world with a prescribed prior injury. A difference at a training stage cannot by itself tell us which particular connection matters. No connections change while the biter is returning.
