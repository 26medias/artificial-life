# Can a beetle change an old habit after a failed trip?

[The original detour](detours.md) · [How the beetle senses the ground](../DETOUR.md) · [Research log](README.md#118--can-a-beetle-change-an-old-habit-after-a-failed-trip)

In the earlier experiment a beetle could find a way around wood but failed every time we made its usual route too long. What if it got another chance?

We can give it a memory of the last trip. There are two quite different ways to use it. The first experience could settle a preference forever. Or a later failure could change it again. Both strategies can look good if the ground never changes.

## What the circuit can learn

Every trip starts at the same pose in a [clearing with one long and one short route](detours-design.md). We replenish 120 steps of reserve and reset the four fast neurons. A trip ends at the berry or on exhaustion. This is a repeated test with an externally supplied restart. The animal doesn’t have to navigate home or survive a failed trip.

Only three new private values persist between trips. They start at zero. After a trip the body supplies one signal `r`, +1 for eating and −1 for missing the meal. The three values `m` change together.

```text
next m = tanh(A m + b + r × (B m + c))
```

Here `A` and `B` are learned three by three matrices. The vectors `b` and `c` each have three entries. A further four by three matrix mixes the current values of `m` into the four steering neurons’ biases throughout the next walk. The original 49 steering parameters, 24 update parameters and 12 mixing weights all start from random draws. One steering circuit has to discover the routes itself. No supplied opposing skills, coordinates, side labels, trip number, switch flag or instruction for when to reverse direction. Training is offline. Private state changes during a sequence without changing the learned matrices.

## Development work

We tried seeds 360101–360104 while choosing the architecture and search. Moving one distribution toward the best candidates often settled on a single good route. Keeping separate groups of candidates sometimes produced adaptation. Two preliminary circuits trained on steady ground ate on most later trips but almost never recovered after a switch. Of three different pilots with a multiplicative feedback term and occasional changes in training, two recovered to some extent and one did little better than a fixed route. Several things differed between those tests. We will repeat the final setup on development seeds 360101–360103 for illustration and exclude them from all follow-up estimates.

## The matched comparison

Use 24 fresh training seeds, **361001 to 361024**. Train the same architecture twice from each seed. The two searches share starting weights, mutation draws, initial poses, scent fields, meal positions and training budget.

- **Steady.** One route is short throughout an animal’s six trips.
- **Changing.** Train exactly as in steady for 300 rounds. From round 301 through 840, independently exchange which route is short with probability 0.18 between successive trips. The walker gets no warning.

Each round uses 16 new layouts. Run each with one top and one bottom short route and use complementary schedules on each pair. Within a sequence all geometry except the long end stays fixed. Use the original layout sampler with seed `10000 × training seed + round`, counting rounds from zero. Round the base wood coordinates and half-extents to multiples of 1/16384 before extending an end in single precision. The near face then stays identical in the two copies.

Score each meal on step `t` as `1 − 0.15 × (t − 1) / 120` and each failure as zero. Average over all trips and paired layouts. There is no reward for changing, repeating or taking a particular path.

Use 32 independent groups of 16 candidates. In round one sample all 85 numbers independently from a normal distribution of mean zero and standard deviation 1.25. Each subsequent round, retest the best member of each group and 15 of its variants. For each variant draw the probability of changing each number as `min(1, 0.035 × 30^u)` and the standard deviation of its additive normal change as `0.04 × 40^v` with independent uniform `u, v` in [0, 1). Ties go to the first candidate, the incumbent when present. After the final round evaluate the 32 survivors on **64 fresh paired layouts** with seed 362001 and the respective training schedule. Use the best mean score, resolving ties in group order. No selection on test fields.

## Try to break the habit

Test all networks in double precision on **256 fresh layouts** from seed 362101, each with both possible starting sides. Use the ordinary coordinates with the seven-unit extension in double precision, as in the previous study. Test 12 trips on each schedule. Training used only six.

1. Keep the same side short for 12 trips.
2. Swap sides immediately before trip 5 and leave them swapped.
3. On that same sequence, make the feedback at the end of trip 5 report a meal regardless of the actual outcome. Leave the real steps and scoring untouched. Return to true feedback after that one intervention.
4. Repeat the single switch but erase all three private values between every trip.
5. Switch immediately before trips 3, 6 and 9.

**Primary prediction.** After the first changed trip, brains trained on changing ground will reach more meals than their matched steady counterparts. On schedule 2, average actual success on trips 6–8 over all 512 starts for each network. Subtract steady from changing within each training seed. Report the mean difference in percentage points, individual differences, count positive and a descriptive 95% interval from 32,768 paired resamples of whole seeds with NumPy seed 118095. Keep failures and ties. The interval conditions on the test layouts.

**Secondary checks.** Report performance before the switch, on unchanged ground and after later switches. Compare real with false feedback on trip 6 and with erasure over trips 6–8. Inspect how long gains persist after the training horizon. Compare arrivals with a separate JavaScript implementation and check that an intervention after trip 5 leaves the first five trips unchanged.

A rigid controller that always follows one side can reach at most half the meals by that route on the paired starts. One better adapted to these tests could exploit the two complementary alternatives without recognizing a location or planning a path. We will not take evidence of feedback use as evidence of either ability.
