# Can a body calibrate its own sense of intake?

[Artificial Life](../README.md) · [Plan 76 in the research log](README.md#76--can-an-animal-tell-how-big-a-meal-really-is) · [Glossary of senses](../GLOSSARY.md#senses) · [Read the results](relative-intake.md)

> A gain of two units in one body might register as four in another. Here an animal can compare each meal with its own recent average. We test whether that helps use an inherited rule for choosing how to feed.

The same inherited choice rule can steer a [stationary filter](prospecting-design.md) and a [mobile body](mobile-trials-design.md). The two bodies report different quantities to the rule. An experimenter converts the mean per-movement intake to units of .03 for the mobile body. In the first mobile block the descendants selected under hidden improvements collected 87.61 units in the second half when scraping started to work. Doubling just the feedback reading reduced this to 39.03.

We have seen results from the first three selection blocks and parts of the first two mobile blocks. This follow-up uses new test worlds. The weights have already evolved in the stationary body with ordinary readings. None are fitted again.

## What can change inside the body?

Use every newborn from the 64 populations selected under the **rise** timing rule. Keep the same motor networks in each body. Give each individual one of three ways to report a completed meal to its inherited circuit.

- **Raw.** Report the amount measured by the receptor, as before.
- **Recent.** Report that amount divided by a private running reference. Before the division, move the reference one eighth of the way toward the latest amount. Use the arithmetic mean for the first eight completed meals, starting at the first one.
- **Early.** Use the same calculation through the eighth meal. Keep that reference fixed thereafter.

Use zero if the reference is zero. No body counts an observation before its first action. The reference does not depend on the option, the current habitat, the returns that were missed or the intake of other individuals. The rule for updating it is designed. The choice circuit and its private activity are unchanged. Only the circuit's weights are inherited. This tests an optional form of sensory adaptation with a known limitation. A real improvement in food can also raise the reference and gradually reduce the apparent size of a good meal.

## Change the gain without changing a meal

We multiply the measured amount by a gain after a choice has earned its actual food. The choice circuit never sees the gain or a change signal. Consumption and the physical world still depend on actions. Keep the same starts, choice draws, physical opportunities and disturbances across conditions.

1. **Constant gain.** For raw signals test one quarter, one and four times the original reading. For both adaptive rules the normalized input is unchanged by a constant positive factor in exact arithmetic. Test this property directly with powers of two, including zero meals and different gains per individual. Run each adaptive condition at unit gain. Check equivalence on small matched simulations before using this identity in the comparison.
2. **Changing gain.** Start with unit gain. Report meals 33 through 64 at one quarter or four times the former gain. Repeat for all three rules. Meal 33 can affect choice 34 at the earliest. Test for any difference in behavior before then. Meals are reported at the next decision, so the last meal cannot influence behavior in this life.
3. Use the original unchanging unit gain as the reference for both comparisons. Count the cost or benefit of introducing these new rules when no calibration problem exists.

There are eleven simulated conditions per body and population. Each starts with empty private state.

## Test the same choices in both bodies

**Filter.** Use the exact six schedules and forced trials in the [filter tests](prospecting-design.md), 16 new lifetimes per individual, evaluation seeds 185101–185104. Treat the scheduled yield change after 32 decisions as the comparable opportunity. Before the first new choice of that filter, ordinary flow and meals cannot reveal the change.

**Mobile.** Use all eight motor pairs, balanced within each population as in the [transfer study](mobile-trials-design.md). Use seeds 185201–185204 with the same batching procedure. Each choice lasts 32 movements. At the midpoint, the disk starts or stops opening the ground, or its effect stays unchanged. Keep the bodies, locations and fields continuous. All 16,384 individuals face each test. Measure food and choices over time, including trials in which the previously poor motor is never engaged.

## Outcomes

The **primary comparison** asks whether updating a reference helps after a change in gain. In the mobile body, after scraping begins to work, compare intake over the last 32 choices for recent versus early calibration. Average the two gain changes equally. The two copies should agree through their eighth meal but can diverge before the gain changes. Also report the difference after subtracting the recent versus early gap with unchanged gain. This second contrast uses matched physical histories through choice 33 within each rule.

Compare with raw feedback under fixed and changing gains, and with the corresponding outcomes in the stationary body. Report impacts on both constant environments, the ability to use a newly useful option and the response when a motor stops working. Include raw food units within each body. Compare directions across bodies, since a filter decision and a 32-movement interval cost different amounts of time.

Average within each source population. Report each evolution block as well as 95% pointwise descriptive intervals from 32,768 paired resamples of all 64 whole populations, seed 185301. Motor pairs are shared across those populations. The estimates apply to these inherited circuits, sensing laws, motor banks and tests. A method can remove a dependence on units by construction and still make decisions worse.
