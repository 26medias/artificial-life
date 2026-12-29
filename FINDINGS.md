# What have the creatures learned?

Imagine an animal that flees when you approach, follows its neighbors or goes back to a place where it ate. A little code can make each of those things happen. In **Artificial Life** we try to find out how much an animal can discover for itself, and which experiences make a difference.

[Meet one animal](https://26medias.github.io/artificial-life/vivarium.html) · [See how its brain works](README.md#inside-pips-brain) · [Look up a term](GLOSSARY.md) · [Research log](research/README.md) · [Search the studies](https://26medias.github.io/artificial-life/#studies)

Each answer below gives the short version. Open the evidence to see the measurements, the controls and the failures. A result belongs to the particular creature and world in that study. Some brains trained before the test. Others learned new skills during their lives. In the population experiments, parents can also pass traits to their children.

## Choose a question

- **Perception and memory** · [Link sight and smell](#can-smell-retrieve-a-memory-formed-through-sight) · [Avoid a familiar injury](#what-happens-after-an-injury) · [Learn inside one life](#learning-within-one-life)
- **Action** · [Learn to move](#can-a-body-teach-itself-how-to-move) · [Get around a log](#can-a-creature-walk-away-from-food-to-reach-it) · [Use a loose object](#can-a-body-discover-a-use-for-a-loose-object)
- **Social behavior** · [Individual differences](#can-identical-bodies-learn-different-ways-to-interact) · [Flocking](#can-groups-discover-flocking) · [Learn from a neighbor](#can-a-neighbor-benefit-from-anothers-experience)
- **Evolution** · [Follow a population](#follow-a-population) · [What offspring inherit](#from-personal-memory-to-inheritance) · [Learning and reproduction](#can-learning-spread-even-when-it-shortens-life)
- **Experiments to try** · [Browser experiments](#browser-experiments) · [Run locally](README.md#reproduce)

## Follow a population

When every memory costs food, how much memory is worth carrying? In worlds where familiar meals stayed predictable, families ended up with room for more memories. When the same meal could have a different effect on every visit, they ended up with less room.

[Compare two families](https://26medias.github.io/artificial-life/inspect.html?record=community-503.json) · [What is inherited?](research/capacity.md)

<details>
<summary>Follow a newborn through two worlds</summary>

Nine founders enter a world of moving materials. Each sees nearby surfaces and other bodies through an occluded optical image. There are no labels for food, threats or neighbors. Contact changes the body. A neural controller uses what happened to choose its next movement. Individuals compete for limited resources, reproduce, age and die.

[**Inspect two populations**](https://26medias.github.io/artificial-life/inspect.html?record=community-503.json) · [Run the example](examples/community.py) · [Selection and replication](research/capacity.md)

Both panels start with the same founders. On the left, a material's effect stays constant. On the right, each surface gets an independent effect. Select body 9, jump to its first frame and follow its parent. The newborn inherits a limit on how many associations it can store. It starts with an empty memory.

| Timescale | What changes in this experiment |
|---|---|
| A decision | The body samples the current scene. Attention, recurrent state and internal concentrations influence motor requests. |
| A lifetime | The organism stores sensory associations and updates a private set of neural weights after contact. |
| Generations | Inherited capacity varies through mutation. Survival and successful reproduction change its distribution. |

The body, metabolism, inheritance and memory update rules are designed. The shared neural weights were trained before these populations started. After 2,100 ticks, mean inherited capacity rose from four to **4.63 entries** with predictable materials and fell to **2.76** when outcomes were random. [A repeat with four times as many worlds](research/capacity.md#a-surprising-neutral-result-led-to-a-replication) found a similar gap. Blocking retrieval nearly removed the difference in the original experiment.

</details>

## How general is the framework?

A single feeding rule can run a rooted organism, a swimmer or a hopper in a network of places. A trained brain can travel between some bodies too. It needs a way to interpret the new senses and send useful commands to the new body.

[Build the hopper](BUILD_A_CREATURE.md) · [Move a trained brain](research/mosaic.md) · [Edit a body](https://26medias.github.io/artificial-life/build.html)

**Can a new body make an animal look hungrier?** [Counting every feeding command twice](research/arms.md) raised the probability of eating on the first decision from 40.28% to 44.79%. That almost exactly matched a body with eight real arms. On slowly regrowing ground, however, the eight-arm animals lived 6.19 steps longer than the four-arm animals with the duplicate commands. Let them walk and that difference shrank to 0.97 steps.

**Can a useful body become a trap for its descendants?** Two opposite arms let a creature return to the same two meals. [Slow the regrowth](research/angles.md) and that shape becomes rare. On new shores, those animals lived 19.57 steps against 34.18 with fast regrowth. [Move the food under them](https://26medias.github.io/artificial-life/lineage.html) and they still come back, yet live 33.82 steps. In this experiment we choose parents in proportion to lifetime. Only arm angle can evolve.

<details>
<summary>Which parts we exchanged</summary>

The runtime separates the habitat, body, receptors, controller and inheritance. A single designed response can operate a rooted body, two different mobile bodies in 2D, an inertial body in 3D and a graph hopper. Learned controllers are tested on narrower sets of compatible sensors and actions. Changing a motor or receptor can break a learned strategy even when the software interfaces still work.

</details>

## Can smell retrieve a memory formed through sight?

An animal sees two materials, touches them and learns which one hurts. Later it gets only a mixture of smells. It can often tell which experience to recall. Teaching each animal to connect its own senses works in daylight, yet using that connection in a crowd at night can be costly.

[From sight to smell](research/coincidence.md) · [A newborn with a differently wired nose](research/rewiring.md)

<details>
<summary>From one encounter to a population at night</summary>

Two sensory encoders learn from simultaneous scenes before any contact has consequences. An individual then sees two new materials. One helps it and the other hurts it. In a fresh scene, [smell alone retrieves the right outcome 72.8% of the time](research/coincidence.md). In a repeat, breaking the link between the senses drops accuracy to 49.7% while preserving every same-sense score.

[![Recall through a second sense across different bodies and scenes](results/coincidence/evaluation/coincidence.png)](research/coincidence.md)

[Sample a chemical trail](FRAMEWORK.md#read-a-moving-chemical-trail) · [Train shared memory keys](FRAMEWORK.md#share-memory-keys-between-senses) · [Compare controls](research/coincidence.md#test-the-link-separately)

What happens when the body can move? A motor trained only in light [used those memories to avoid injuries in the dark](research/nocturnal.md). Open [a familiar danger](https://26medias.github.io/artificial-life/inspect.html?record=nocturnal-dusk.json) and [a change of consequences](https://26medias.github.io/artificial-life/inspect.html?record=nocturnal-reversal.json). At tick 49 the same choice protects the body in one world and costs it a gain in the other.

Can that link form inside one life? Give every body a different order of smell channels and 54 zero synapses. After 64 simultaneous scenes, [recall on new materials reached 67.5%](research/rewiring.md). Changing the connections reduced recall to chance. Further experience restored it. [Build a private sensory projection](FRAMEWORK.md#learn-a-sensory-association-inside-one-life).

During continuous movement, [all seven follow-up motors benefited from the connection they acquired](research/twilight.md). Multiplying the learning rate by five reversed the result for every motor. [Branch a life at nightfall](examples/branch_senses.py) to compare two different ways of remembering the day.

What if the ability to form this connection is inherited? In a crowded world of drifting materials, the learning lineage moved more at night and took [46.5% of the time lived](research/daylight.md) against a lineage without the connection. At first dusk, bodies recalled outcomes with 79% accuracy for materials they had touched and 37% for those they had never touched. In fresh populations, [making night movement free for everyone](research/night-cost.md) raised the learners’ share from 46.7% to 50.6%. [Run a population through nightfall](FRAMEWORK.md#put-sight-and-smell-into-a-shared-habitat).

Can the body learn when to use the link? A [trained gate](research/arbitration.md) gave it 60% weight during aimed approaches and 14% in a crowd. It beat every fixed mixture across those settings combined. Reversing material effects at dusk made the gate costly. In a separate test, exchanging four internal concentrations changed a movement to rest. Moving [prevented an injury](https://26medias.github.io/artificial-life/inspect.html?record=arbitration-injury.json) in one encounter and [missed a gain](https://26medias.github.io/artificial-life/inspect.html?record=arbitration-gain.json) in the other. [Test the command independently](FRAMEWORK.md#trace-a-single-change-in-action).

</details>

## Can a body teach itself how to move?

Give every animal a motor that points a different way and let it practice. Then reverse the motor without warning. An animal that remembers its old movements too well can have a much harder time learning the new controls.

[Follow the reversal](research/motor-learning.md) · [Try a rule that learns when to forget](research/consolidation.md)

<details>
<summary>Energy, survival and the timing of forgetting</summary>

Every individual gets a motor attached at a different angle. It can sense the stock around it and its own energy. All action weights start at zero. After 320 ticks of practice we turn the motor halfway around without warning. In the last 80 ticks of the test, **12 of 1,024** full-retention learners gained energy. With 1% decay per update, **1,017** did. Keeping a memory also had a benefit. The full-retention learners gained more energy when the motor stayed put.

[![Energy and survival before and after a hidden change to the body](results/motor/learning.png)](research/motor-learning.md)

[Inspect the full field and local readings](https://26medias.github.io/artificial-life/inspect.html?record=motor-reversal.json) · [Learn an action policy from scratch](FRAMEWORK.md#learn-a-policy-inside-one-life) · [Reversal and transfer tests](research/motor-learning.md) · [What happens when the rate of forgetting is inherited?](research/learning-ecology.md)

With births and deaths, populations in stable worlds evolved to keep more of their movement weights. When descendants of each population competed for the same resources, the stable lineage stayed ahead even in changing worlds. The [competition test](research/learning-ecology.md#do-descendants-do-best-at-home) separates a change in the inherited trait from a survival advantage.

Can the body decide when to forget? We trained a second network on short lives. Its only output to the learner is how much of its old policy to keep. In a mixture of stable and reversed motors, [learned timing improved net energy by 58.7%](research/consolidation.md) over the best of eleven fixed rates. A direct recurrent network slightly outperformed the version with two decaying concentrations.

[Watch the internal signals change](https://26medias.github.io/artificial-life/inspect.html?record=motor-regulated.json) · [Does the regulator spread when it can be inherited?](research/gate-selection.md)

</details>

## Can a creature walk away from food to reach it?

[Move a log in the clearing](https://26medias.github.io/artificial-life/detour.html) · [Follow one turn](DETOUR.md) · [See the data](research/detours.md)

Yes. Give a walker two feelers, three scent readings, a sense of the last blocked step and four private values. Train it on whether it finds food and how soon. On a new set of barriers that open away from dinner, all 24 trained brains found all 512 meals apiece. Each successful path included at least one step away from the food. Matched brains trained on open ground got stuck.

We could predict a failure before each test. Make the route each brain had favored in a separate set of walks too long and leave the other short. None reached dinner. Reverse which route was long and every one succeeded. The animals can't sense the far end at the start. Finding out the hard way costs time. This test reveals how the route depends on earlier training, while leaving open what a beetle with time to turn back might do.

### Can a failed trip break a habit?

[Try the return trip](https://26medias.github.io/artificial-life/again.html) · [Compare two versions of the same memory](https://26medias.github.io/artificial-life/again.html#memory) · [Read the results](research/return-trips.md)

We trained new beetles that could carry three private values between walks. They learned from a report of a meal or a miss. In 24 pairs we trained one on a route that stayed short and the other where the short route sometimes changed. We never gave either one a map or feedback on which direction to try.

After four visits we exchanged the long and short routes. On trips 6–8 the group trained with changes reached **61.6% of meals**, compared with **33.2%** for steady training. Leave the route alone and steady training wins by 17.4 percentage points. Clearing memory helped the steady group after a swap and hurt the other group.

[Five of the apparent winners](https://26medias.github.io/artificial-life/again.html#exceptions) got exactly the same meals and misses with all their memory between trips erased. Beating a partner with a bad habit can look like adaptation. Resetting the animals between visits is part of the test. It leaves open whether they could do this while having to survive and make their own way back.

## Can identical bodies learn different ways to interact?

Here a pump can transfer energy when two animals touch. After a little experience, some individuals often try to take energy and others rarely do. Copy an individual and the two copies keep similar habits even among different strangers.

[How a habit starts](research/first-exchange.md) · [A change of neighbors](research/individuality.md)

<details>
<summary>How we tested whether a habit traveled with the animal</summary>

Six bodies each learn two actions at once. They can move and use a pump to take or offer energy during contact. They all start with the same empty policy. In an identical scene after learning, a quarter of the individuals tried to take energy with a probability below 3.3%. Another quarter did so with a probability above 88.6%.

[![Movement and pump choices for 1,536 individuals in the same two physical scenes](results/exchange/individuals.png)](research/exchange.md)

We moved copies of each individual into two new groups of strangers and let them keep learning. After 512 decisions, [their tendency to take energy was still recognizable](research/individuality.md). Erasing their learned weights removed that consistency. Success at gaining energy was much less predictable.

What started these differences? Allowing a single early withdrawal to succeed [raised the probability of trying again by 8.9 percentage points](research/first-exchange.md) over a thousand decisions later. Giving the learner the same reserve reading after a failed attempt produced a similar effect. The extra attempts had little effect on final net energy per tick.

[Compare the two lives and their senses](https://26medias.github.io/artificial-life/inspect.html?record=exchange-sensing.json) · [When does the ability to take or offer energy spread through a population?](research/pump-access.md)

[How the two actions are learned](FRAMEWORK.md#learn-more-than-one-action-at-a-time) · [Individual differences, sensory controls and the cost to a group](research/exchange.md)

When two actions overlap, an organism can have trouble telling which one helped. We let a network [choose which action to reinforce](research/credit.md) each tick. It improved early net energy by 27.5% over the best fixed lottery. Always reinforcing both worked about as well early on when we lifted that restriction. [Changing one sensory frame](research/credit-memory.md) showed how long the regulator kept using it.

</details>

## What happens after an injury?

An animal can learn from a single painful touch. Whether it gets away the next time also depends on what it can see, how fast it can turn and how much it needs a meal.

[Give Pip two different memories](https://26medias.github.io/artificial-life/vivarium.html) · [Exchange one record](research/recall.md)

<details>
<summary>What the brain knows about hunger and damage</summary>

When injury and nourishment come from the same meal, the right action depends on two competing needs. [Giving a neural regulator the body's own readings](research/hunger.md) increased survival by 3.15 steps across eight training runs. A version with faster changes to its signals survived 32 of 48 steps on average.

In [a follow-up](research/need.md), refusing a familiar meal could mean starving. With a full reserve history the difference in the willingness to risk injury between hungry and frail bodies was 66 percentage points. Changing only the last reading gave 12 points. Five controllers usually ate when refusing was lethal. Two almost always refused. Their total survival was similar.

</details>

### When is a risky meal worth taking?

If waiting will kill you, a meal that hurts can still be worth taking. Two copies with the same memory of a harmful meal took very different risks when one was hungry and the other was badly injured.

[What the animal could sense](research/risk.md)

<details>
<summary>How much hunger alone explains</summary>

After one injury, a [moving learner](research/risk.md) touched the same material on **83.73%** of approaches when facing starvation and **9.36%** when facing fatal injury. A harmless experience with the same appearance also left hungry bodies more likely to make contact. Subtracting that difference left 50.38 percentage points. Stopping the motor system from reading the contact record reduced this extra gap to 3.32 points.

[Watch the two choices](https://26medias.github.io/artificial-life/inspect.html?record=risk.json&tick=11) · [Move the controller into another environment](FRAMEWORK.md#move-a-trained-controller-into-an-unfamiliar-field)

[Restoring the reserves](research/after-hunger.md) left a difference of 14.93 points in the willingness to take a familiar risky meal. Three identical sensory frames later the difference was only 1.21 points. By then, exchanging just four internal concentrations made each copy repeat the other's movements.

</details>

### What if nothing comes to the body?

Learning what to do when food approaches leaves a harder problem unsolved. When the food stayed still, most of these animals starved.

[Remove the moving meals](research/scatter.md)

<details>
<summary>What changed when we added competitors</summary>

The same learned controller [found a stationary meal](research/scatter.md) in 31.98% of lives. Without vision it found one in 20.37%. Even with vision, 93.28% died of starvation. With drifting food, a body that stayed still reached a meal in 64.98% of lives. How often an organism eats can tell us as much about the environment as about its ability to search.

With [eight competitors](research/visible-rivals.md), we changed who could consume a meal separately from what reached each eye. When competitors were invisible, sharing the supply shortened life by 1.66 decisions. With shared food, making the competitors visible cost another 0.31 decisions. This controller trained alone.

</details>

### Can a creature learn how a player treated it?

An animal treated a visitor that fed it differently from a visitor that hurt it. Exchange their appearances and much of the response followed the disguise. A game could make use of that memory, but the animal can be fooled.

[Meet the two visitors](research/visitors.md) · [Bring your own player](HOSTING.md)

**What if you come back alone?** [Return as a firefly](https://26medias.github.io/artificial-life/vivarium.html?firefly=Pip) to two animals. You fed one and stung the other. At low energy, the one you stung came back in [939 of 1,792 tests](research/firefly.md). In all 939, it arrived later than the one you fed. We spotted this delay after counting contacts.

<details>
<summary>Appearances, hidden identities and personal history</summary>

One visitor gave a meal. A second visitor caused an injury. When they [returned from opposite sides](research/visitors.md), the previous feeder reached the vulnerable creature first in 77.85% of returns. Exchange their appearances and this dropped to 15.01%. Swapping their host identifiers had no effect. One of the seven follow-up brains showed the opposite result even though it avoided every solitary return by the one that had hurt it.

[Steer a visitor](https://26medias.github.io/artificial-life/nursery.html) · [Put the brain in another simulation](HOSTING.md)

</details>

### Avoiding a second collision

**When does the memory help?** We hid one bite memory for one second. Across seven trained brains, an average of 50.8% escaped if the interruption came while the biter aimed. Just 34.2% escaped if it came as the charge started. [Freeze a decision](https://26medias.github.io/artificial-life/brain.html#measurements) · [See the timing comparison](research/timing.md)

**Was the memory necessary?** [Rewind training](https://26medias.github.io/artificial-life/brain.html#training). Halfway through, seven brains escaped every controlled chase, including when the memory was gone. By the end of training, [removing it cost 497 escapes](research/swimming.md). In one of those brains even [waiting four seconds before the first bite](research/second-chances.md) changed the next escape. Testing only brand new animals missed a dependence on one slowly changing signal.

**What else was in view?** [Move the blue swimmer](https://26medias.github.io/artificial-life/vivarium.html?eye=4). A turn toward danger becomes a turn away. The same parts of the eye still see the predator. [Seven other networks](research/line-of-sight.md) also responded to the position of a neighbor, with mixed results for which position made a visible predator matter most.

First the creature has to see an approach coming. Then it needs a reason to dodge. With four pictures and a record of an earlier injury, many creatures escaped. A faster return or a near miss could expose a costly mistake.

[Test the eye](https://26medias.github.io/artificial-life/vision.html) · [When dodging hurts](research/passing.md)

<details>
<summary>Collision tests, rival families and lingering reactions</summary>

An approaching surface hurts the body once. When the same material returns, [a body with a four-image eye avoids 85.9% of direct impacts](research/escape.md). With a single image at a time it avoids 24.0%. Both can remember the past and neither receives the surface's speed or distance. Suppressing two private forms of associative memory erases avoidance. Silencing the hormone system after the injury leaves avoidance intact.

[Watch a gain and an injury change the next choice](https://26medias.github.io/artificial-life/inspect.html?record=escape-conditioning.json) · [Remove three images before the choice](https://26medias.github.io/artificial-life/inspect.html?record=escape-preview.json)

In a [new test on the same controllers](research/recall.md), injured bodies with four-image eyes escaped 89.0% of repeat approaches. [Replace just their contact record](https://26medias.github.io/artificial-life/inspect.html?record=recall.json) with one from a twin that benefited and none escaped. Their other memories stayed in place.

Two controllers avoided every direct return but [steered into near misses on opposite sides](research/passing.md). Watch [one turn](https://26medias.github.io/artificial-life/inspect.html?record=passing-161037.json) and [its opposite](https://26medias.github.io/artificial-life/inspect.html?record=passing-161061.json) at tick 17. Six other controllers avoided all 6,144 passes in the same test.

If the surface vanishes before a second impact, [the encounter can still change a later choice](research/aftereffect.md). Some controllers became more willing to approach an unfamiliar surface. Others became less willing. Switching the recorded hormone signals had a much smaller average effect than changing the earlier scene.

In [competition for drifting resources](research/competition.md), the four-image lineage accounted for 57.3% of time lived across seven follow-up comparisons. It lost in the pilot pair. The four-image residents took more injuries per tick in the follow-ups. They also moved more, found more resources and had more offspring.

When we [continued motor training inside living populations](research/residents.md), the resulting lineages accounted for 58.7% of time lived against their earlier versions. Was seeing other residents during training responsible? Against controllers trained with neighbors blocking light but reflecting none, they took 52.3%. The uncertainty interval includes an even split.

In [21 new paired comparisons](research/specialization.md), we tested the same competitors under both optical conditions. The lineage trained with visible neighbors took **53.8%** of time lived with visible neighbors and **48.5%** with dark ones. Every pair shifted in the same direction.

</details>

### Earlier experiments with direct measurements of motion

These animals had a speed reading. That makes it possible to test whether a creature learns to avoid speed itself, even when it has never seen the particular fast object before.

[Try a different object at the same speed](research/motion.md)

<details>
<summary>How different cues become warnings</summary>

[Compare two lives](https://26medias.github.io/artificial-life/inspect.html?record=encounter-contact-503.json) that differ only in what happened at first contact. When the same material approached again, the trained hybrid usually moved toward it after benefit and away after injury. It even withdrew when the material was already moving away. In free movement, 41% of lives escaped injury entirely.

[![Contact probability, propulsion and free outcomes across matched controllers](results/navigation/approach.png)](research/approach.md)

An unfamiliar material produced a surprise. [After an injury, some organisms approached a new material more readily](research/priors.md). Changing how good and bad encounters were correlated during training reversed that behavior. Swapping parts of two individuals’ memories helped distinguish what they remembered about a particular surface from what they expected of a new one.

[Experimental controls and failure cases](research/approach.md) · [Compare private memories](research/priors.md#swap-parts-of-two-memories) · [Reproduce the encounters](research/approach.md#reproduce)

What happens in [a crowd of eight persistent neighbors](research/markings.md)? The same trained navigator learned which markings accompanied a gain or a loss. When each neighbor's behavior was predictable, 82.1% survived a swap that preserved what the markings meant. Only 28.8% survived a swap that reversed it. When neighbors learned their own behavior, the navigator still responded to the markings, with little change in final survival.

[Speed can also predict injury](research/motion.md). After one fast contact, the trained body changed its response to a different surface at the same speed. [Watch a return](https://26medias.github.io/artificial-life/inspect.html?record=motion-fast-601.json). It sometimes moved away even when the surface was already receding.

What if speed and appearance disagree? We trained [four ways to compare a new surface with past contacts](research/evidence.md). Each individual kept its own record of which predictions came true. After six encounters it assigned the correct outcome 95.5% probability when appearance mattered and 98.7% when speed mattered. The same confidence made surprise reversals costly. [Run a paired forecast](examples/evidence.py).

In a [moving body](research/anticipation.md), [swapping just four private scores](https://26medias.github.io/artificial-life/inspect.html?record=anticipation-swap.json) reversed its choices on unfamiliar combinations. Can a body [learn when to forget](research/revision.md)? After the first reversal, an immediate neural response kept 5% of the influence of older records. Its twin in an unchanged world kept 77%. [Follow one lifetime](examples/revision.py).

When the world changed, [gradual forgetting](research/relearning.md) cut injuries from 3.76 to 2.19. It also changed [which experiences a body collected](research/sampling.md). In a [reproducing community](research/seasons.md), newborns inherited a retention rate and started with empty records. After 2,048 ticks the mean rate reached .596 in stable worlds and .436 where outcomes reversed repeatedly.

Facing an [active pursuer](research/pursuer.md) exposed a limit. An early injury report bought about 14 ticks of life at one speed and cost about 31 at another. [Replay an encounter](https://26medias.github.io/artificial-life/inspect.html?record=pursuit-fast-521.json) to see how the same response can have different consequences.

</details>

## Can a body discover a use for a loose object?

A disk can scrape a trail of food out of the ground. An animal that could only turn ended up pushing the disk and eating along its trail. Some untrained networks already did this. We can measure how useful pushing was without assuming the animal planned it.

[Replay the same paths without scraping](research/abrasion.md)

<details>
<summary>Where pushing came from and why it could be hard to stop</summary>

A body could steer, see nearby surfaces and feel the ground. The only score was food eaten. All eight searches selected controllers that pushed a disk and fed on the trail. [Watch the disk move at tick 11](https://26medias.github.io/artificial-life/inspect.html?record=surface-disk.json). The first extra food arrives at tick 19.

The body took 13.02 units on average. Replaying its paths without the disk scraping the ground left 2.88. Some random networks were already effective. [Picking the best starting candidate](research/abrasion.md) gave most of the benefit. Continued selection made useful pushing more common. The controller kept pushing a fixed disk, even when it gained nothing from doing so.

[![Measured intake and food made available by pushing before and after selection](results/abrasion/abrasion.png)](research/abrasion.md)

Can that habit change? With two motors and a private learner, the mean chance of choosing the pushing motor [passed 50% after two feeding intervals](research/bouts.md) when scraping became useful. It took 34 intervals to fall below 50% when scraping stopped. Learning beat random choice, while always using the pushing motor yielded more food over the whole life. [Run both futures from one checkpoint](FRAMEWORK.md#learn-when-to-use-an-inherited-motor).

Can the same learning rule work in unrelated bodies? We trained a [selector in a stationary filter feeder](research/transfer-choice.md) and transferred it to the moving body. A network reading three recent decisions beat the better fixed motor by 3.85 food units. The version with four accumulating signals per option often failed to try the newly useful skill. [Follow two copies of one body](https://26medias.github.io/artificial-life/inspect.html?record=choice-report.json) given different reports about the same meal.

How does a body discover an opportunity? When a previously smooth disk began exposing food, it raised the chance of trying the pushing motor within twelve decisions by [only 0.27 percentage points](research/departure.md). The simpler network tried it in nearly every case, even if the disk stayed smooth.

When [the timing of change shaped inheritance](research/prospecting.md), 92.3% of descendants tried a poor filter within twelve decisions in a test where it became useful. With fixed yields during evolution, 28.8% did. The original founders tried even more often but barely responded to a good meal. [Build the circuit](FRAMEWORK.md#give-each-body-its-own-rule-for-choosing-a-motor).

We put the [same inherited circuits in moving bodies](research/mobile-trials.md). When scraping began exposing food, descendants of the changing environments collected 87.54 units, compared with 68.18 for descendants of stable environments. Always using the scraping motor yielded 93.33. Doubling only the reading given to the circuit cut the first group's intake to 37.23.

Can the body set its own scale? A [running average of recent meals](research/relative-intake.md) added 19.42 units when the sensor gain changed during a life. At the original gain the same adjustment cost 10.89 units. A stationary filter showed the same tradeoff. The rule for setting the reference was designed.

</details>

## Can groups discover flocking?

Yes, in some settings. We selected groups for surviving hunger and pursuit. When we took away the hunter, some of the groups kept swimming together. Whether the flock itself bought them time is still an open question.

[Scatter a living group](https://26medias.github.io/artificial-life/flock.html) · [The selection experiment](research/pressures.md)

<details>
<summary>How we measured close travel and tested survival</summary>

[Scatter a group in the live experiment](https://26medias.github.io/artificial-life/flock.html) · [Read a swimmer’s eye and repeat the test](FLOCKING.md)

**Yes, under some survival pressures.** When we [combined hunger and pursuit](research/pressures.md), groups traveled close together in the same direction on **53.65%** of measured steps in a separate test without a hunter. With either pressure alone it was less than .01%. Each candidate brain steered the whole group. Only time alive counted toward selection.

[![How the two pressures affected alignment, group travel and survival](results/pressures/pressures.png)](research/pressures.md)

[Hide the neighbors](https://26medias.github.io/artificial-life/inspect.html?record=surface-peers.json) and the same brain stops producing flocks. Even [a single false turn](research/pressures.md#can-one-apparent-turn-spread-through-the-group) influenced bodies outside the original line of sight one decision later. A different controller selected without images of its peers survived about as long without flocking.

**Could one founder spread this behavior?** In [mixed populations](research/mixed-travel.md), families with ordinary vision took 56.85% of time lived when they began with half the founders. When they began with only one of 14, their share fell from 7.14% to 5.80%. [Follow founder 5 and its descendants](https://26medias.github.io/artificial-life/inspect.html?record=mixed-travel.json) as we change the consequence of a single kind of encounter.

When we [changed one family's eyes at a time](research/companions.md), the family gained 338 decisions from seeing its peers if the others could see too. With the others' peer vision blocked, the gain fell to 55. The family's share of total time changed much less because the entire population lived longer with mutual visibility.

Bodies got [40.3% of their food](research/openings.md) from ground that others had opened earlier. Blocking access to earlier work by others reduced the survival benefit of accurate motion cues from 9.88 to 7.03 steps. Seeing that motion did little to increase the rate of solitary visits to recently opened cells.

**What if no one ranks the groups?** In [8,192 steps of births and deaths](research/turnover.md), 479 of 896 populations survived with inherited, mutable steering. Almost all surviving worlds had just one family left. On fresh ground, their descendants traveled together on 2.96% of steps, compared with 10.68% for random families of the same sizes and zero for the original mix of unrelated founders. The descendants survived 10.4 steps longer than random families. The test used a lower energy cost so enough founders could reproduce.

We then gave [the same relatives different companions](research/relatives.md). Groups using a single descendant's steering rule traveled together on 4.61% of steps. Mixing descendants from the same family reduced this to 2.81% and cost .93 steps of life in a separate test under pursuit. Both assignments outlived groups using their original founder's steering rule.

</details>

### What else can look like a flock?

Even animals swimming in separate worlds can seem to travel together if they react to the same drifting food. Try laying their paths on top of one another.

[Watch the overlap](https://26medias.github.io/artificial-life/inspect.html?record=overlays.json) · [Read the test](research/neighbors.md)

<details>
<summary>What happens when we change what neighbors see</summary>

An apparent flock can form even when each body lives alone. [Follow body 6 in two overlays](https://26medias.github.io/artificial-life/inspect.html?record=overlays.json). Eight isolated bodies meet the same kinds of drifting materials on the left. At tick 100, three of them pass the group travel test. In the [full comparison](research/neighbors.md), rearranging the same paths across unrelated environments brought alignment back to chance.

When real populations shared resources, seeing other bodies increased time lived. Traveling trios appeared in **2.7%** of worlds with visible neighbors and **30.5%** with transparent neighbors. Every follow-up controller aligned less with neighbors it could see.

We selected 40 neural weights for time alive under pursuit. There was no reward for alignment or proximity. With direct strikes, selection favored groups traveling in the same direction while **increasing** the distance between neighbors. When nearby bodies could interfere with targeting, groups clustered tightly and traveled in different directions.

[![Agreement and spacing of selected and unselected groups, with survival controls](results/collective/alignment.png)](research/coordination.md)

[Inspect paired worlds](https://26medias.github.io/artificial-life/inspect.html) · [Read the evidence and limitations](research/coordination.md) · [Reproduce the experiments](research/collective.md)

In [320 populations selected through individual reproduction](research/dispersal.md), the effect of seeing peers depended on who else could see them. Under interference, individuals raised with siblings lived **7.4 ticks longer** with peer vision when their companions also had it. When the companions’ peer signals were blocked, the focal individual lost **2.9 ticks** by seeing peers. [Test one body at a time](research/dispersal.md#what-if-only-one-individuals-vision-changes).

With [neural steering on both sides](research/hunt.md), vision still helped. Against a short-sighted pursuer it added 6.8 ticks of life. Groups traveled in the same direction at wide spacing. A controller selected with random ranks met the close-travel test on 99.5% of ticks and died much earlier. [Inspect the rays behind a turn](https://26medias.github.io/artificial-life/inspect.html?record=optics-short.json).

On [a surface that bodies can open and deplete](research/grazing.md), survival selection favored close spacing. The groups met the full collective travel test on only 5 of 196,608 measured ticks. Making each body rely on its own openings reduced intake on those same paths by 42%. [Watch the same controller on two surfaces](https://26medias.github.io/artificial-life/inspect.html?record=grazing-transfer.json).

How long can two strategies persist together? With [birth, aging and inheritance](research/succession.md), a mixed population lasted 135 ticks longer than the average of the two single-type starts. Every surviving mixed world lost one of the two types by tick 2,304. [Follow a family](https://26medias.github.io/artificial-life/inspect.html?record=succession-mixed.json).

</details>

## Learning within one life

### Can a body learn routes before it needs them?

The animal explores while full. Later we empty one of two food stores. Given a planner it can use its own records to find the right food. If many places feel alike, even a detailed memory can send it down the wrong path.

[Pick which food runs low](https://26medias.github.io/artificial-life/routes.html) · [Why the route can fail](research/context.md)

<details>
<summary>Different memories, exploration and the move off the grid</summary>

An individual explores for 192 movements with both stores full. Empty either one. On a plane with distinct textures, the body reached the newly needed nutrient within six movements in **98.86%** of tests. Limiting foresight to the next command gave 50.85%. Changing the destinations in memory while preserving the one-step predictions gave 45.44%. With four repeating textures, the planner succeeded in 25.33%. The same pattern held in a volume and a directed network.

We supplied a planning algorithm. Each body learned which sensory changes and intake followed its own commands. The learner never saw a map. [Look at the first movement and the errors](research/routes.md) · [Build a private memory](FRAMEWORK.md#learn-routes-from-sensory-changes)

Can the preceding sensation and movement help it recognize a place? With four textures, adding that history improved success by **16.31 percentage points** in a network, 5.84 on a plane and 0.07 in a volume. On a plane with distinct textures, success fell by 67.71 points. Arriving by a new route often left the body unable to recall what it had done there before. [See the cost of a more specific memory](research/context.md).

Choosing a memory by how well it predicted the next sensation led to a meal in **55.51%** of tests. A single memory keyed by the current sensation reached 56.85%. The choice tracked how often textures repeated. Within a body type and texture setting, we found little evidence that each individual had found a better match for its particular surroundings. [Compare the three memories](research/forecast-choice.md).

With both stores draining from birth, [learning from the lower store](research/sustenance.md) improved it by 0.80 percentage points over choosing a memory uniformly. One fixed choice did better on average. When every site had a distinct texture, 45.75% of the bodies using the current sensation alone repeatedly entered one nutrient site and never reached the other. [Try removing a preference without deleting the routes](FRAMEWORK.md#choose-a-memory-from-its-consequences).

The body can also learn [when to ignore a familiar route](research/exploration.md). With distinct textures on a plane, letting the individual time its own random movements raised the lower store by 4.36 percentage points over reassigning those decisions between individuals. A fixed one-in-four probability still gave slightly higher reserves. [Try the movement selector](FRAMEWORK.md#choose-when-to-try-another-movement).

When movement became continuous and subject to small disturbances, all 1,056 individuals on the plane reached both nutrients. Both stores remained above zero on only 7.80% of the later steps. After a meal, the chance of reaching the other nutrient within fifteen steps fell from 83.76% on the grid to 18.40% here. [Compare discovery and repeated feeding](research/wayfinding.md) · [Calculate time between visits](FRAMEWORK.md#measure-how-often-an-individual-gets-back).

</details>

### When a creature feeds again, has it learned to return?

Often the animal kept going and found another copy of the same meal. When we removed the extra supplies, some brains could still use hunger to choose between two remembered places. The direction they were already moving could hide that ability.

[Change the approach](https://26medias.github.io/artificial-life/returns.html) · [Test another agent](PROBES.md)

<details>
<summary>Paths, copies and the effect of the last step</summary>

[Giving it a record of its own movement](research/odometry.md) raised the mean lower store from 4.43% to 17.67% on a plane. Yet nine of eleven controllers usually steered away from the endpoint of the last meal of the scarcer nutrient. The world wrapped around. A body moving straight ahead could cross a boundary and find food again.

[Follow the same lives on an open plane](research/tiles.md) with a repeating pattern of identical sources. Of all return meals, 82.79% came from another physical copy. In a second branch, only the nearest source of each kind continued to deliver food. Nine controllers ended with a mean lower store of zero late in the trial. Limiting the supplies also reduces their density. The observed path tells us where a creature ate, while a change in reserves alone cannot tell us its strategy.

[![Three routes on repeated terrain and the same routes after removing duplicate sources](results/tiles/paths.png)](research/tiles.md)

What if a creature [trains with only one of each supply](research/homing.md)? Keeping the same initial weights and number of experiences raised its mean lower store on a fresh open plane from 1.19% to **44.13%**. Every one of the eleven follow-up pairs improved, even on the original repeating ground. In three dimensions the average rose from 0.02% to 13.55%.

[What if we put four different brains in the same body?](research/comparators.md) One tracked how far each meal was and which way it lay. Another could track distances only. The first kept both food stores above zero on **68%** of steps in the second half of a long trip. The second did so on less than 0.1%. We supplied the machinery for tracking motion. Training determined what each brain did with that information.

[![The first creature eats almost immediately, then misses out for hundreds of steps. The fourth is slow to find food but returns to it repeatedly.](results/comparators/journey.png)](research/comparators.md)

When the same creature needs a different nutrient, [does it change direction](research/sites.md)? Five fixed-trained brains kept moving to the site ahead even when they needed the other one. With both sites to the sides, they reached the right one in 71.52% of returns and the wrong one in 4.53%. [Try the test on your own policy](PROBES.md).

[What if we change just one reading of the last movement?](research/heading.md) In a new group of 24 brains we kept the actual path and gave the network the feeling of coming in sideways at its first choice. Both copies reached their own needed site in 83% of pairs, up from 51%. Changing only the record of the last command gave 44%.

[![A straight approach, a side approach and one changed reading of motion. On the original path a single change separates the hungry copies.](results/heading/approach.png)](research/heading.md)

On a route the animal chose, [swap the levels of its two food stores](research/diversion.md). The animal now needs the food it just left. Hiding two signals about the last step for one decision increased correct first meals from **41% to 85%** after the swap. On ordinary trips, it reduced them from 95% to 80%. All 24 brains showed the tradeoff in both two and three dimensions.

</details>

### Which other experiences change a choice?

A single taste can change which material a creature tries next. A few repeating distractions may leave that memory intact. The same number of unfamiliar contacts can erase it.

[Follow a first taste](research/adaptation.md) · [Fill the memory](research/retention.md)

<details>
<summary>What happens as new experiences pile up</summary>

A material can nourish one individual and hurt another. Its effects can change during a life. A modular controller combines attention, neural secretion, explicit decay, episodic recall and private online weight changes. The same trained weights encounter fresh sensory signatures in each world.

[![A reversal exposes the cost of a previous preference and shows how quickly a single experience fades](results/adaptation/learning.png)](research/adaptation.md)

Across five training seeds, the hybrid averaged **0.591 net benefit per decision**. A recurrent baseline with nearly the same parameter count averaged 0.478. A much larger recurrent model with comparable private storage reached 0.535. Resetting all private state brought scores near chance. Removing endocrine signaling barely changed this task's score. The study separates those findings from claims about emotion or survival.

```bash
python -m examples.experience
python -m alife.experiments.evaluate_adaptation --root results/adaptation/policies
```

[Methods and limitations](research/adaptation.md) · [Sensory transfer](research/perception.md) · [Replay one life](FRAMEWORK.md#inspect-replay-and-intervene)

[How long should a memory last?](research/retention.md) Updating similar cues in the same five entries preserved a strong response through 64 contacts with three recurring materials. With 64 distinct materials it failed. Larger stores helped in stable environments but could keep an organism acting on obsolete information.

[When do internal signals matter?](research/regulation.md) In some movement controllers, swapping endocrine activity during the first experience changed what they did at a later encounter. Transferring only the resulting recurrent state carried much of that effect. Other fits reached similar behavior with little dependence on the swapped signals.

</details>

## Can learning spread even when it shortens life?

Learning to break a feeding habit can help families persist. When we isolated newborns, the same tendency to learn shortened their lives on average. How much a parent can give its offspring is one possible explanation.

[Switch off the inherited ability](research/offspring.md) · [Count what parents can afford](research/fecundity.md)

<details>
<summary>The costs to individuals and benefits to families</summary>

An organism can starve while eating. [Pause a memory for one decision](https://26medias.github.io/artificial-life/bloom.html?step=5#fork) to see how the timing of a meal can change the rest of a life. [Watch two copies](https://26medias.github.io/artificial-life/inspect.html?record=roaming.json&tick=4) with the same surroundings, reserves and action draws. The one with recall remembers that a material was harmless. It keeps feeding from a tip that now supplies less than the cost of living. At 25% replenishment, [36.83% of stationary bodies](research/depletion.md) starved during a run of harmless meals from one spot. Moving food beneath them removed this pattern.

We gave each individual [three private weights](research/motor-history.md) that can favor or suppress repetition of recent commands. A learning rate controls how strongly changes in reserves affect these weights. We started a population with that rate at zero and let children inherit mutations. They were born with empty memories. The survival of individuals, the ability to provide for offspring and the persistence of populations gave different answers.

| Question | Intervention and observation |
|---|---|
| [Does the learning rate evolve?](research/brood.md) | With 30% replenishment, the mean reached .618 for anchored bodies. After 2,048 decisions 69.8% of worlds remained occupied, compared with 55.7% when the gene was silent. Moving bodies showed a smaller shift and lower persistence. |
| [Does it help the individual?](research/offspring.md) | In a fresh solitary life, the inherited rate cost 6.89 steps compared with switching it off. Reversing its sign was much worse. |
| [Can a shorter life still provide for more offspring?](research/fecundity.md) | A separate test set the rate to one or zero. Alone, learning allowed .77 more transfers at a cost of 8.53 steps. With competitors, learning allowed 1.24 more transfers at similar lifespans. |
| [Can selection change what reinforces an action?](research/valuation.md) | The inherited weight on resources given to newborns rose by .241 relative to a silent copy. At the mean weights this offset most of the loss from reproduction in anchored bodies. |
| [Which part helps descendants compete?](research/lineage-test.md) | In direct competition, removing the transfer term from a rival gave the original family a lead of 0.29 living bodies, with an interval spanning zero. Removing energy feedback gave a lead of 8.92 in anchored bodies and 0.28 in moving ones. |
| [Does the value of an outcome change during life?](research/revaluation.md) | With alternating supply and slow regulation, inherited connections from internal signals changed the reinforcement on 95.31% of eligible steps. The advantage of having evolved with these connections active remained unclear. |

These tests isolate different parts of the life cycle. The transfer test uses surviving families, and the parent test removes offspring immediately. Neither determines the fate of the descendants a particular parent would have raised.

</details>

## From personal memory to inheritance

**Would you pass on a warning?** When we [gave a baby its parent's last bite memory](research/warnings.md), the share bitten fell from 15.29% to 5.64% if the same visitor remained dangerous. If the danger switched, the old warning made the average outcome worse. Try the switch with [Pebble](https://26medias.github.io/artificial-life/colony.html). We chose what to copy.

A child can start life without any of its parents’ memories and still treat a familiar family food differently from a dangerous one. In our test, one experience of its own could outweigh that inherited tendency.

[Watch the first encounter in the data](research/disposition.md) · [Compete on familiar ground](research/home-ground.md)

<details>
<summary>Tendencies, recognition and inherited appearances</summary>

**Can a newborn distinguish surfaces its ancestors encountered?** After about 100 generations, [inherited connections between light and a memory circuit](research/disposition.md) increased the gap in first contact between safe and harmful materials by 7.19 percentage points compared with an independently mutating silent copy. In fresh worlds it was 4.50 points. Personal experience could reverse the tendency. [Visit a related population](https://26medias.github.io/artificial-life/nursery.html) and inspect a child's weights and empty records.

**Does that inherited response help a family compete?** [Put two families on the same ground](research/home-ground.md), one with the inherited response and one with those connections set to zero. Reversing which foods hurt cost the first family about three percentage points of its share of time alive. This repeated in new worlds. We are less sure that the family reliably wins at home or how much depended on a predictable relationship between color and injury during evolution.

The same frozen controller can operate in a spatial habitat with limited local stores, births and deaths. [Changing the body](research/mosaic.md) reveals a failure mode. Momentum can carry an organism past the material it sensed. Moving its receptor tips to the possible landing points more than doubled mean net benefit in the tested body.

[Can selection find a useful placement?](research/inheritance.md) After roughly 19 generations, descendants with inherited receptor traits outperformed founders in fresh worlds with empty memories. The advantage depended on the motor they evolved with. A control that redraws each newborn's traits and a neutral genetic marker help isolate what inheritance contributed.

Can an organism's private memory shape what another population looks like? When a navigator learned to approach a beneficial surface, some harmful surfaces [evolved a similar marking](research/resemblance.md). They had a better chance to reproduce if they made contact. No one rewarded resemblance. After 128 generations, 54 of 160 populations accounted for nearly all successful contacts in a fresh test.

[![Inherited markings, contacts in 160 populations and transfer to a different navigator](results/resemblance/selection.png)](research/resemblance.md)

[Watch the navigator respond to a lookalike](https://26medias.github.io/artificial-life/inspect.html?record=resemblance-frequent.json) · [See what it remembered at each bearing](research/resemblance.md#follow-one-individual)

By [generation 512](research/discovery.md), 88 of 160 populations made contact in over half of new trials. When we moved those markings into [a crowd with no fixed order of encounters](research/crowd.md), a neighbor with a selected marking took 34.5% more energy on average than one with a neutrally inherited marking. The advantage shrank when four neighbors wore related markings.

</details>

## Can a neighbor benefit from another's experience?

An observer can learn to refuse something after seeing it hurt a neighbor. The effect depended on where the observer looked and how we trained its brain. In a different world, even the amount of food left after a stranger’s meal could teach a newcomer what to eat.

We also tried giving a swimmer the memory of a bite directly. [Watch Moss get away](https://26medias.github.io/artificial-life/vivarium.html?chase=0&case=46002&net=B). Now follow the red biter to the end. In [8,960 paired chases](research/two-swimmers.md), warned swimmers suffered 320 fewer bites, while their companions took 193 more. One of the seven trained brains accounted for 192 of those extra bites.

[Change what the observer sees](https://26medias.github.io/artificial-life/witness.html) · [Send a preference down a chain](research/chains.md)

<details>
<summary>What the observer knew and how preferences traveled</summary>

An observer saw two other bodies absorb unfamiliar materials. One body was injured and reflected less light. When the observer received its first offer, it opened with probability **96.40%** if the earlier recipient stayed intact and **2.60%** if it got hurt. Exchanging the memories reversed the choices. The effect depended on the arrangement of the scene. Moving the paths sideways by .18 units left a gap of just **7.50 percentage points**.

The strongest result came from training on matched pairs of lives. With independent scenes the mean gap was 21.25 points. Six of eleven independently trained networks gained nothing in the paired test.

Can the observer connect different parts of a scene? We [separated the images](research/neighborhood.md) so no ray ever saw both an incoming material and its recipient. Comparing nearby readings when writing a memory gave a gap of **48.30 points**. Restricting the comparison to the same ray reduced the gap to nearly zero. Shuffling the bearings made all eleven networks more likely to accept the harmful material.

[Try hiding the injury](https://26medias.github.io/artificial-life/witness.html?arm=constant) · [Compare sampling methods](research/witness.md) · [Build a memory for a new receptor array](FRAMEWORK.md#remember-what-followed-a-sensation)

One body ate while a second could only observe the local stores. We refilled every store and shuffled their positions before the second body's first meal. [Watching the supply change](research/observation.md) raised the probability of a helpful choice from **49.99% to 99.72%**. A one-frame rule did just as well. When the first body had opposite needs, a strong acquired preference made recovery difficult.

[![Memory updates during a delay and recovery after a misleading observation](results/observation/memory.png)](research/observation.md#why-did-the-preference-disappear-during-the-wait)

[Try four conditions on CPU](examples/observation.py) · [Remember a site before acting on it](FRAMEWORK.md#remember-a-site-before-acting-on-it) · [Inspect all six fits](results/observation/evaluation/)

What if only the first body gets feedback? After [16 transfers to new observers](research/chains.md), the final observer gave the founder's beneficial materials a **98.98%** chance of being chosen. Blocking one transfer brought this back to 50%. The last two individuals still agreed on the exact material 99.70% of the time.

Starting with random neural weights, populations evolved for 3,000 generations on the energy retained by each individual. After one body made contact, its unexposed neighbor chose the beneficial material 82% of the time in sibling pairs. The same test with partners from different populations gave 50%. Even populations raised with only their own scent reached 63% when allowed to smell one another for the first time.

[Follow a single release](research/origin.md#from-a-local-measurement-to-a-different-decision) · [Compare all 384 populations](research/origin.md) · [Rebuild two lives from inherited synapses](examples/inheritance.py)

A chemical trace can also serve as [private memory](research/field-memory.md). Swapping [only the older deposits](research/persistence.md) between opposite experiences changed later choices. In another experiment, individuals unable to sense their own releases could [use a partner’s response](research/return.md). Replacing the scent sent to a sibling cut the original sender’s success from 85.5% to 31.6%.

A different path to the behavior uses [reinforcement learning](research/signaling.md). Partners with the same trained weights nearly always agreed on which material would help. Changing partners often reversed the result. Whether individuals [retained the ability to emit](research/signal-maintenance.md) depended on the cost of emission and which individuals grew up together.

</details>

## Browser experiments

[**Meet Pip**](https://26medias.github.io/artificial-life/vivarium.html) · [A guide to the pond](POND.md) · [Watch a flock form](https://26medias.github.io/artificial-life/flock.html)

Start by changing just one memory in Pip. Then try a different kind of brain. The fourteen swimmers in the flock don’t store a bite memory. Each senses its own surroundings and can choose which way to turn.

[**Test a trained eye**](https://26medias.github.io/artificial-life/vision.html) · [Prediction accuracy and limits](research/looming.md) · [Browser checks](tests/eye.test.cjs)

Change a trajectory. The final image can stay the same while an approaching surface starts moving away. Compare two neural forecasts against the actual time of contact. Try doubling the size, distance and speed of a surface to see how the same four images can lead to different outcomes.

[**Move one receptor**](https://26medias.github.io/artificial-life/aperture.html) · [Study and measurements](research/aperture.md) · [Python example](examples/viewpoint.py)

Let the organism choose a fifth view, then override it. Which rays change? Raise the price of looking or switch to an eye trained with fewer close calls. Both models run in your browser.

[Original colony](https://26medias.github.io/artificial-life/colony.html) · [Conditioning](https://26medias.github.io/artificial-life/conditioning.html) · [Reversal](https://26medias.github.io/artificial-life/reversal.html) · [Prototype guide](PROTOTYPES.md) · [Game integration](ECOSYSTEM.md#embed-a-single-forager)

The earlier browser simulator runs interactive experiments with its own policies. The [trajectory inspector](https://26medias.github.io/artificial-life/inspect.html) instead plays measurements from the headless research framework.
