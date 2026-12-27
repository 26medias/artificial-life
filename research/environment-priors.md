# What can one contact reveal about other materials?

The [approach experiment](approach-design.md) assigns two positive and two negative effects to four materials in each world. In the first completed hybrid fit, an injury made **contact with a new material more likely**, even as it reduced contact with the same material. The pilot had not shown this contrast. This motivates a follow-up on the distribution of training worlds. The early observation informed the design of this test.

## Predictions from the environment

Change how signs are assigned at the start of a world. All four materials are still drawn from the same spectral distribution. Their effects remain constant during a life. No new input tells the controller how signs co-vary. Pair the locations, spectra, velocities, choices of material for each surface, training budget and neural initialization.

| Assignment law | New material beneficial after one benefit | After one injury |
|---|---:|---:|
| Two positive, two negative | 1/3 | 2/3 |
| Independent fair signs | 1/2 | 1/2 |
| Half the worlds use positive probability .8 and half .2 | .68 | .32 |

The last row follows by weighting the two possibilities by the probability of the observed outcome. Each law has marginal probability one half for the first encounter. In the last two designs an entire world may have only one sign. This changes the available opportunities for reward. It is one reason to compare **actions on identical probe scenes** rather than ranking agents by their raw home-world reward.

Train five additional hybrids in each of the second and third distributions. Match the original training budget and seeds and retain all final weights. Test all three groups on the same single-contact probe, with a fresh seed. We predict that the novel-cue effect will shift as a function of the training distribution while the familiar-cue effect remains positive. There is no reason for contact probability to equal the conditional probability of benefit. Learning more about a material can change future returns. Costs, body limits and risk can matter.

## Can the controller distinguish the number of distinct materials from repeated encounters?

In a more stringent paired history, hold the sequence of bodily effects fixed. Supply two positive and two negative encounters. In one branch the same beneficial material appears twice and the two harmful materials are distinct. In the other the two benefits are distinct and a single harmful material appears twice. Use all six orders of the same effects and randomize the spectra. The final test is a fourth material not encountered in either branch.

Under the balanced law the fourth material must be beneficial in the first branch and harmful in the second. Under fair independent assignments the posterior remains .5 in both. In the mixed environments the first branch gives evidence for fewer positive materials. The number of positive contacts, energy account, time and most recent outcome all match. Measure the difference in contact and first movement. A weak result on this test would limit the interpretation of a strong one-contact effect. A network can learn a useful response without representing an explicit count.

These are post hoc tests of a model family. The hidden assignment law was designed. Even a response consistent with conditional probabilities would not establish that organisms implement an explicit probabilistic inference algorithm.
