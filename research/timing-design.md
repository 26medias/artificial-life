# When does a bite memory matter?

[Watch Pip](https://26medias.github.io/artificial-life/vivarium.html) · [Research log](README.md#113--when-does-a-bite-memory-matter) · [Brain diagram](../README.md#inside-pips-brain) · [Glossary](../GLOSSARY.md)

Pip has been bitten once. The same biter comes back, waits one second and charges. If the memory triggers an escape at first sight, losing access during that first second could be costly. If Pip keeps using the warning to steer as the biter closes in, losing access later could matter more.

## What prompted the test

While tracing [the pond](../POND.md) through its actual neural network, we noticed that the two copies of Pip initially aim almost the same way. On the first step of the return, the copy with a bite memory steers more strongly. The one without that memory soon turns back.

In the illustrated pond (world 87, movement network 197011), blocking the warning only during the first 12 decisions still allowed an escape. Blocking it only during the next 12 led to a bite. This example and the earlier 256 ponds helped us choose the question. None contribute to the new estimates.

## The test

Use the eight existing movement networks from [the risk study](risk.md). Report the network behind Pip (197011) separately. The other seven are independent runs of the same training procedure (197017, 197029, 197037, 197049, 197061, 197071 and 197079).

Start each in the **same 256 fresh ponds**, numbers 41001 through 41256. No player actions. Keep the standard pond body, feeding schedule, lighting, approach and physics. Each pond begins with one animal. Count a case as eligible if at the beginning of the second approach (step 192) the animal is alive and has the first biter’s contact record. Make this choice before simulating the second attack. Report exclusions per network. Conditioning on a previous injury selects animals that got close enough to be hurt.

At that instant make six copies of the state. A decision takes 1/12 second. The biter is stationary for decisions 1–12, then commits to a straight charge on decision 13. The encounter ends at contact or a miss, by decision 39. A copy can move differently during the aiming period, so the biter’s final line of attack can also change.

| Name | When can the animal read the bite record? |
| --- | --- |
| Always | Every decision |
| Never | No decision |
| First only | Decision 1 |
| Aim only | Decisions 1–12 |
| Hide during aim | Decisions 13 onward |
| Hide during early charge | Decisions 1–12 and 25 onward |

Temporarily skip **only the original bite entry** during memory lookup. All the other memories, the light reaching the eye, neural weights, private history, health and body mechanics initially match. Each copy then experiences its own consequences. The treatment never moves the animal or informs its brain of an attack time. As a check, compare hiding the entry throughout with actually removing it at the start.

## What counts

Count a recorded miss on the second approach as an escape. Verify every eligible copy resolves to one of those outcomes. The **primary comparison** is the escape rate with the warning hidden during aim minus the rate with it hidden during the first second of the charge. We predict a positive difference. Both interruptions are scheduled for 12 decisions, though a bite can end the second window early.

Report paired outcomes (only the first condition escaped, only the second, both and neither), the difference in percentage points for each network and the equal-weight mean across the seven non-development networks. If a network has no eligible ponds, mark it unavailable and state the number contributing. Use a descriptive 95% interval from 32,768 resamples of whole non-development networks, with replacement and NumPy generator seed 113095. This describes variation across training runs on this pond panel. Seven runs give limited precision. Keep the 256 worlds together within each network. Do not treat thousands of encounters as thousands of independent brains.

Report all six rates. Compare always reading with never reading, and with reading only during aim. Show how often the first stored warning changes the strength and direction of the first steering request by reporting the median change in length and median unsigned angular difference, omitting angles if either request is too small to turn the body (length at most 0.025).

The phase of the attack is also a change in distance, retinal motion and time left to escape. This test cannot separate those. It asks when **access** helps in this particular encounter. It cannot tell us that memory normally comes and goes, that a creature feels fear, or that the same timing would apply to a different predator.
