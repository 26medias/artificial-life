# Who gets bitten if a second swimmer has a warning?

[The eye](line-of-sight.md) · [What counts as a warning?](../POND.md) · [Earlier study of passing on a memory](warnings.md) · [Glossary](../GLOSSARY.md)

An animal sees an attacker and gets away. In a pond with two animals, that could mean the other animal got bitten instead. Can a warning change which of them is hit? Can it change whether either gets hit at all?

## Why follow both animals?

In [the last test](line-of-sight.md) the same biter in the same part of the eye could provoke different movement requests depending on where a neighbor was. To find out how much this mattered, we let the two swimmers move. The biter aims at the first, follows a straight charge, then leaves after its first bite or a miss.

In pond 87 we paused at the charge and introduced Moss 67.5° aside. Neither animal got bitten. Then we copied Pip’s contact record for the earlier bite into Moss’s empty memory before continuing. This time the biter caught Pip. We also looked at other starting angles and all eight brains in a simpler test with the same pond number. Sometimes a warning spared Moss, sometimes a bite happened later and sometimes the other swimmer was caught. These explorations included making Moss invisible to Pip while leaving both bodies able to make contact.

## What changes in the test?

The plan precedes measuring new ponds 46001–46256. Keep the development brain Pip separate from seven other trained swimmers A–G. Run each of the eight brains in all 256 ponds. Use the [controlled return](line-of-sight-design.md) with four seconds before the initial bite. The first animal has a record of the bite and starts at 65% energy and health. The biter has just appeared and will spend twelve decisions aiming at that swimmer. Record the chase with the original animal alone.

Add a second, newly hatched swimmer 1.4 units from the first animal. Put it directly in front of the biter, 22.5° or 67.5° to either side, exactly as in the steering test. Use the ordinary new arrival’s body, needs and private state. The two animals use the same trained network. The newcomer has never eaten, been injured or seen the scene. The biter still targets the first animal.

Compare four copies of each of these five starting arrangements.

1. Both visible. The newcomer starts with empty memory.
2. Both visible. Give the newcomer a copy of the first animal’s bite entry. Keep the first animal’s entry.
3. Empty memory again. This time the first swimmer cannot see the newcomer. Its body is still there, can bump into another swimmer and can be bitten.
4. The same one-way invisibility, with the bite entry supplied to the newcomer.

We replace only the entry describing the earlier touch and its effect. We supply no experience of swimming, no internal signals and no extra injury. The newcomer can always see the original swimmer. In the two invisible cases, light passes through the newcomer on its way to the first swimmer. Use the same visibility throughout the chase. Neither animal gets a label for the biter, the other swimmer’s role or the current condition. Check that the original animal’s first image and steering match across warning conditions and match the lone swimmer when the newcomer is invisible. Keep the normal order of events, turning limits, contact mechanics and attacker speed.

## What will we count?

Follow each charge until its first bite or miss, at most 39 decisions. The three possible results are **first swimmer bitten**, **newcomer bitten** and **both safe**. Retain the contact or miss step. These are short encounters. A bite does not kill either animal at this health.

The **primary prediction** is that the newcomer gets bitten less often with the copied warning when both are visible. Compute the bite rate with empty memory minus the rate with the entry in percentage points, averaging equally over the five placements, then over ponds and then over the seven other networks. Report all seven effects, their signs, and a descriptive 95% bootstrap interval for their mean. Resample whole networks with replacement 32,768 times using NumPy default generator seed 365021, holding ponds fixed.

Two further questions are essential to interpreting that number. Does the change in the newcomer’s risk leave the first swimmer safer or more exposed? How often does the pair escape without a bite? Show the full three-by-three table, including changes that cancel when averaged. Include the lone and invisible controls, the same outcomes by placement and the results for Pip separately. Treat these further comparisons as exploratory. Report any exclusions or failed controls.

A copied entry is a controlled intervention by the host. We have not supplied a way to decide whether to warn another animal. A newcomer taking a bite gives no evidence by itself that either animal has learned to protect the other.
