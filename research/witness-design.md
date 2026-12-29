# Can a body learn what to avoid by seeing another body get hurt?

[Artificial Life](../README.md) · [Plan 101 in the research log](README.md#101--can-a-creature-learn-what-to-avoid-by-watching-a-neighbor-get-hurt) · [Glossary of learning](../GLOSSARY.md#learning) · [Read the results](witness.md)

> A creature sees something touch a neighbor. If the neighbor is hurt its appearance changes. Later the observer can take or refuse the same material before it has any personal experience of the consequences.

A [previous observer](observation.md) used changes in the amount of a resource. [Solitary visual learners](visible-rivals-design.md) could see other bodies but had no training among them. Here an organism sees two other bodies encounter unfamiliar surfaces. The outcome changes how much light their bodies reflect. Later, one material reaches the observer from a new direction. It has never touched either material. Can it use the earlier change before its first contact?

## A visible consequence with no message

Use an anchored observer with a full circular eye. In front of two other anchored bodies, two small discs travel radially **away from** the observer toward the other bodies. Draw each material independently in six optical bands. Randomly choose which damages tissue, independently of its appearance. Both passive feeders absorb whatever reaches them. They do not try to communicate. Damage takes four fifths of the recipient's integrity. The remaining fraction multiplies its surface reflectance. The two coatings are independent of each other and the food.

The initial geometry is deliberately favorable. Place the feeders 1.15 units away at two random bearings separated by 135 to 225 degrees. They have radius .14 and start at full integrity. Discs of radius .105 start at range .67 on the same bearings. They advance .20 units per step. An opaque disc initially hides much of its recipient. Absorption removes the disc. The organism can see the exposed body in the following images. Three more independently colored stationary surfaces at range 1.8 contribute unrelated optical structure. The observer samples all 64 directions with .025 independent Gaussian noise per band. It receives only the nearest reflectance on each ray plus that noise. There is no mask, address, neighbor identity, motion channel, damage reading, timer or indication of which rays to trust.

After four frames, remove the demonstration scene. Give the eye three frames of empty space and noise. Offer one of the two materials from an independent direction at range .32. The probe moves .20 units toward the observer of radius .09. Its opening can admit or exclude a disc at contact. The actor can operate the opening on every step. Only the decision when the probe arrives can affect the outcome. The new scene contains no other body. There is no previous contact, change in the observer's own stores or material-specific signal available before that decision.

## A memory of changes

Let an encoder and decoder process each noisy optical reading. Carry one frame of sensory embeddings. At each bearing, a learned function of consecutive readings proposes what to write about the earlier one. Allocate writes by learned scores among all directions plus the option to make no write. The memory is a private, decaying matrix. Reading uses the current optical embedding. The same operations apply at every time and direction. The later test may show the same material at an unrelated bearing. No hand-coded rule says which optical change means danger.

A shared neural policy chooses whether to open using the current visual field and recalled values. The body receives +1 for taking the helpful material, −1 for the damaging one and zero for abstaining. Use the sampled action and its actual consequence for the policy gradient. Include a small entropy bonus and a reconstruction loss on the observer's own sensory field. No example identifies a damaged body or labels an unchosen action. We supplied the aperture, consequence law, coupling between integrity and reflectance, aligned geometry and memory operations. The question concerns use of that experience. An effect would not by itself imply imitation, empathy or an understanding of another's internal state.

## Development and falsification

Use 237101 for development. Try 1,500 batches of 256 fresh worlds and Adam at .003 with gradient norm limit one, entropy coefficient .01 and reconstruction coefficient .1. Test the normal engine against any accelerated implementation. Verify optical occlusion, absorption timing, no contact before the probe and absence of any effect of another body's damage before the physical change becomes visible. Record development and any revisions before starting new independent fits.

Plan to measure the **difference in probability of opening** between two copies that see the same probe and earlier surfaces but opposite assignments of injury. In the first world the earlier recipient of this material stayed intact and in the second it was damaged. Match the geometry, coatings, sensor errors, probe and random numbers. Only the optical consequence can distinguish the copies before their decision. Report both rates and the outcome of the sampled choices.

Hide the change in reflectance and require exact agreement. Reverse only the displayed response while keeping the observer's own consequences fixed. Substitute unrelated earlier appearances, break the alignment of consecutive readings or erase the private matrix before the offer. Include a longer delay and change the eye's resolution without new training. Report every fit. Compare a memory exchange on matched histories. These controls ask whether the body learned a relation between a particular material and a later change, or simply reacts to average brightness.

### Paired observations

For each fit draw eight batches of 256 fresh scenes using the fit seed plus 1,000. Place a matched pair in each scene. Score the probability of opening after the returning material left the other body intact minus the probability after it injured the other body. With equally likely effects, half this difference is the expected net gain per offer. Also keep the sampled actions under a shared uniform draw and the consequences the observer receives.

For every pair show the same final optical image. In the default setting vary only the assignment of damage to the two materials. The first two frames must agree, as must every frame after the fourth. In additional tests keep reflectance constant, exchange the visible response between recipients, or show two independent materials in the first two frames. Turn the two recipients through a quarter turn around the observer just after contact, or shift the parallel approach paths sideways by .18 units with independent random signs. The latter still allows physical absorption. Test fifteen intervening frames instead of three, and 32 or 128 rays instead of 64, one change at a time. The motor draws stay fixed through all changes. Changing resolution changes the number of noise samples.

For the two memory interventions run the original history once. Branch immediately before the probe. Zero the matrix or give each observer its counterpart's matrix and keep everything else. Require exact equality when the change is hidden or the matrix erased and reversal to within two float32 machine epsilons for both the display reversal and the exchange.

## Development with independent scenes

[Training](../results/witness/policies/237101.json.gz) produced accurate reconstructions of the largely empty image. Mean squared error over the last 50 batches was about .00003. It barely affected [held-out decisions](../results/witness/evaluation/237101.json.gz). The observer opened with probability .440662 after an intact recipient and .440660 after a damaged one. **None of the 2,048 sampled decisions changed.** The largest possible net gain in this task is .5 per offer. The expected gain was .0000011. Keeping the image unchanged or erasing the matrix gave exactly zero difference.

### A change to the training sample

With independent scenes the sampled return varies by a full unit even when the relevant visual effect is tiny. Try averaging the gradient over **matched pairs of lives**. Each of 128 fresh scenes now has a second copy in which only the assignment of injury is reversed. Both get the same sensor errors and motor draws. Keep 256 subjects per batch, the same network initialization, loss, number of batches and test scenes. Each organism still receives only its own observations and its own outcome from its chosen action.

The sampling procedure uses the simulator's ability to reverse a hidden assignment. It is an experimental training aid. The two histories are never combined inside a brain. If both actors accept, their opposite outcomes can cancel updates that would indiscriminately increase or decrease opening. If both refuse neither receives any consequence. Whether useful discrimination follows is an empirical question. Repeat development on 237101 and retain both runs.

## Development with paired scenes

The [second fit](../results/witness/paired/policies/237101.json.gz) changed the result. The [same fresh scenes](../results/witness/paired/evaluation/237101.json.gz) gave opening probabilities of **98.16% and 5.75%**, respectively. The gap was 92.41 percentage points. The sampled net gain was .4617 per offer. Reversing which recipient appeared injured or exchanging just the matrix reversed the gap. With no visible change or with an empty matrix it nearly always opened, for either material.

This result depended on how we presented the scene. Turning both feeders just after absorption left a gap of .01 percentage points. Moving the incoming paths sideways left 5.00 points. With unrelated materials it was .07 points. The eye could change to 32 rays or 128 rays and retain a gap of 87.96 or 94.28 points. Increasing the delay to fifteen frames left 46.81 points. The training and transfer checks reproduced both development fits and their paired tests on the same CUDA device.

## Fixed follow-up

Use the eleven new initializations 237102–237112. From each start, train once with independent scenes and once with matched pairs. Keep the numbers of individuals, actions and parameter updates equal. The paired training method sees half as many different layouts per update. The two methods therefore differ in sampling precision and diversity. Test both controllers on the same 2,048 new pairs per seed with all the interventions above. Keep every fit even if the policy stops changing. Leave 237101 out of every estimate.

The primary measurement is the mean safe minus harmful probability of opening with visible consequences after paired training. Give equal weight to the fresh pairs within each fit and then to the eleven fits. Report **each training method** and the matched difference between methods. Use 32,768 resamples of whole fitted pairs with seed 238201 for descriptive pointwise 95% intervals. The comparisons of training methods, interventions and physical arrangements are secondary. A positive primary result would show that a trained network can use an optical change at another body in this arrangement. It would leave open whether the behavior could arise without experimentally matched training or could transfer to moving groups.

[Pairing during training](../alife/learning/branches.py) · [Test interventions and checks](../alife/analysis/witness.py) · [Evaluation](../alife/experiments/evaluate_witness.py)
