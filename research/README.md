# Research log

**A creature turns away from a moving shape. How could we tell if it learned to do that?**

In Artificial Life we build simulated organisms that can sense their surroundings, make choices and live with the consequences. We can pause a life, copy it and give each copy a different past. This log follows the experiments that helped us understand what changed a creature’s behavior.

[See how a creature works](../README.md#how-a-creature-works) · [Try the live pond](https://26medias.github.io/artificial-life/vivarium.html) · [Search by question](https://26medias.github.io/artificial-life/#studies) · [Glossary](../GLOSSARY.md)

## Follow one discovery

Imagine that the moving shape hurt the creature once before. We initially have at least three explanations for the turn. The creature could see a collision coming. An injury could make it wary of everything. Or it could remember this particular shape.

1. **What could the animal see?** A single picture of a nearby object looks the same whether it is coming or going. [Give the eye four pictures](looming.md) and it can usually tell the difference. In some scenes even four pictures are ambiguous.
2. **Would it get away?** [Let the same object come back](escape.md). Animals with the four-picture eye often escaped after being hurt once. Faster approaches still caught many of them.
3. **What did the bite change?** [Move just the record of the injury](recall.md) into a copy that had been fed instead. That copy escaped almost as often as the injured one. Moving the other internal changes together produced no escapes in that test.
4. **What did it recognize?** [Send back two visitors](visitors.md), one who fed it and one who hurt it. Swap their appearances and the animals often follow the disguise. The experiment gives us a reason to be careful about saying they recognize a person.
5. **What if the animal comes back to someone who hurt it?** [Return as a lone visitor](firefly.md). Sometimes hunger wins. The delay before the animal reaches you can tell you more than the fact that it came back.
6. **Could a quiet wait matter?** [Give the animal four extra seconds before the bite](second-chances.md). Most escapes disappear for one brain even though its memory is just as recent. [Change one internal signal](https://26medias.github.io/artificial-life/brain.html?restore=4#signals) and the escapes come back.

You can [try removing a bite memory yourself](../POND.md). The opening pond is an illustration with one trained brain. The six reports above describe separate experiments. To explore anatomy instead, [give a creature a new body](../BODY_PLAN.md) and see which choices change.

## Pick a question

| If you’re curious about… | Start here | Then try to rule out an easier explanation |
| --- | --- | --- |
| Bodies | [Give a stationary animal a way to walk.](https://26medias.github.io/artificial-life/bloom.html) Why does it stop starving? | [Change how fast food grows back.](depletion.md) Can an animal starve while eating? |
| Training | [When did Pip learn to swim?](https://26medias.github.io/artificial-life/brain.html#training) | [Give an early brain exactly the same warning.](swimming.md) Could it escape without it? |
| Growing up | [Can an animal learn how to steer its own body?](motor-learning.md) | Reverse the controls. Does remembering the old way make things worse? |
| Flocking | [Can a group learn to move together?](pressures.md) | [Let families compete.](turnover.md) Do the ones that survive longest still flock? |
| Attention | [Can another swimmer hide a predator?](https://26medias.github.io/artificial-life/vivarium.html?eye=0) | [Put both in plain sight.](line-of-sight.md) Does it matter where the neighbor is? |
| Warnings | [Give Moss a copy of Pip’s memory.](https://26medias.github.io/artificial-life/vivarium.html?chase=0&case=46002&net=B) Does Moss escape? | [Follow both animals.](two-swimmers.md) Did the warning prevent a bite or change who got bitten? |
| Senses | [Can something seen in daylight help in darkness?](rewiring.md) | [Change the crowd.](arbitration.md) When does smell become misleading? |
| Detours | [Will a beetle walk away from food to eat?](https://26medias.github.io/artificial-life/detour.html) | [Make its usual route too long.](detours.md) Can it turn the other way? |
| Memory | [Watch Hazel miss a meal.](https://26medias.github.io/artificial-life/again.html) Will the next trip be different? | [Give the same brain a false report of dinner.](return-trips.md) Was the miss responsible? |
| Inheritance | [What can a newborn avoid before its first injury?](disposition.md) | [Follow three generations.](https://26medias.github.io/artificial-life/vivarium.html?family=Dew) What changes if we give a baby one of its parent’s [memories](firstborn.md)? |
| Evolution | [Can a useful arm shape disappear?](angles.md) | [Let every parent have an equal chance.](https://26medias.github.io/artificial-life/lineage.html?setting=neutral#families) How much can a family grow through luck? |
| Navigation | [Does another meal mean an animal remembered a place?](tiles.md) | [Move the point of arrival.](sites.md) Can it change course when it needs a different food? |

## How to read the notebook

You can [search the notebook](https://26medias.github.io/artificial-life/#studies) or jump straight to a thread on [escaping injury](https://26medias.github.io/artificial-life/?path=injury#studies), [learning to move](https://26medias.github.io/artificial-life/?path=movement#studies), [flocking](https://26medias.github.io/artificial-life/?path=flocking#studies), [inheritance](https://26medias.github.io/artificial-life/?path=inheritance#studies), [hunger](https://26medias.github.io/artificial-life/?path=hunger#studies), [finding the way home](https://26medias.github.io/artificial-life/?path=routes#studies) or [sight and smell](https://26medias.github.io/artificial-life/?path=senses#studies).

The numbers track questions in the order we asked them. A **design** records what we planned to test. A **study** explains what happened, including failures. **Measurements** are the saved numbers behind it. A **replay** shows one life. A study with no results yet is an open question.

Some tasks use rules we wrote by hand. Others use brains trained before the test, changes during an individual’s life, or inherited differences that spread over generations. A result about one kind of learning may say very little about the others. [How to read the numbers](../GLOSSARY.md#numbers) explains why thousands of encounters with one brain still count as one trained brain.

[Research context](../RESEARCH.md) · [Mission](../MISSION.md) · [Framework guide](../FRAMEWORK.md) · Earlier prototypes on [conditioning](../METHODS.md) and [reversal learning](../REVERSAL.md)

## 01 · Can the same lifecycle support unlike bodies and worlds?

Can a rooted organism and a mobile one share the same simulation? We gave each a way to sense nearby resources and a body that could use them. The same simple rule worked on a flat surface, in a volume and on a network of connected places. We supplied that rule. This first test checks whether we can swap bodies and worlds.

<details>
<summary>See the five bodies, population counts and commands</summary>

**Test.** Run one designed local response on two distinct topologies and four body types. Keep the engine, observation boundary, controller, inheritance and identity rules fixed. The field version uses local directional probes. The graph version observes the same scalar quantity at adjacent sites. Both use a concurrent stock allocation rule. Each world starts with six individuals and has capacity for 16.

| Configuration | CPU mean alive | GPU mean alive | GPU total births | GPU total deaths |
|---|---:|---:|---:|---:|
| Rooted, 2D | 9.16 | 11.09 | 2,928 | 1,626 |
| Inertial, 2D | 16.00 | 16.00 | 4,096 | 1,536 |
| Turn-limited, 2D | 16.00 | 16.00 | 4,096 | 1,536 |
| Inertial, 3D | 16.00 | 16.00 | 4,096 | 1,536 |
| Network hopper | 15.91 | 15.87 | 4,062 | 1,502 |

The census is at tick 400. [CPU results](../results/transfer/cpu.json) use 32 worlds per configuration. [CUDA results](../results/transfer/cuda.json) use 256. The seeds are 1171 on both devices, but the random streams and sample sizes differ. This is a compatibility check. It does not rank strategies, hardware or organism fitness. Several groups saturate the population cap.

**What passed.** The same response ran without topology or species branches. Tests check energy balance, independence of parallel worlds, permutation of population order, newborn reset, sensor occlusion and shared stock allocation. A mixed population test runs anchored and mobile bodies together. A non-spatial test uses exchange between two populations and no coordinates.

**What was supplied.** The port response, metabolism, motion mechanics, mutation rule and growth process are specified by the experiment. No learning claim follows from this test. These tests establish an interface that can carry learned modules.

```bash
python -m examples.transfer --worlds 32 --steps 400
python -m examples.transfer --device cuda --worlds 256 --steps 400
```

</details>

## 02 · What does a smaller picture leave out?

An eye reduced 12 measurements in each direction to eight numbers. From those numbers we could reconstruct a convincing view and the animal still found food. But in dim crowds the reconstruction missed 84.5% of close approaches. A useful eye for one task can be a dangerous one for another.

[Study, assumptions and reproduction commands](perception.md) · [Reference sensor](../alife/retina.py) · [Calibration results](../results/calibration.json)

## 03 · Can a private experience change a later choice?

A creature tastes something new. In one world it helps, in another it hurts. Taking away the ability to recall individual encounters made the creature worse at choosing what to taste next. Its slow internal signals mattered little here, and 64 unrelated contacts were enough to bury a preference.

[Study and limitations](adaptation.md) · [Evaluation results](../results/adaptation/learning.json) · [Branch a life at a single contact](../examples/experience.py)

## 04 · Can the same brain work in another body?

We moved a trained brain from a fixed set of sensors into bodies that could travel on a plane or through a volume. They could still learn what to eat. In a body that kept coasting after a turn, moving the sensors more than doubled the benefit from feeding.

[Spatial transfer, controls and survival](mosaic.md) · [Physical environment](../alife/habitats/mosaic.py) · [Population outcomes](../results/mosaic/lives.json)

## 05 · Can evolution find a better place for a sensor?

Offspring inherited the position of their sensors, with occasional small changes. After roughly 19 generations their descendants did better with fresh memories and new surroundings. Swap the way their bodies move and most of that advantage disappears.

[Experiment, redraw control and common gardens](inheritance.md) · [Population records](../results/inheritance/) · [Recompute paired effects](../tools/inheritance_report.py)

## 06 · Is coordinated movement a survival strategy?

When a hunter could strike an individual, groups learned to travel in parallel while keeping their distance. When a crowd could spoil a strike, they bunched up but faced different ways. The tightly packed groups actually lived less time than a group trained without sight of its neighbors.

[Findings and follow-ups](coordination.md) · [Design](collective.md) · [Replay the recorded worlds](https://26medias.github.io/artificial-life/inspect.html) · [Search histories](../results/collective/search/)

## 07 · Is a bigger memory always better?

A creature with five memory slots still remembered a meal after 64 more encounters if the same three distractions kept coming back. Make all 64 different and it forgot. A larger memory helped until the food changed and old preferences became dangerous.

[Results and caveats](retention.md) · [Design](retention-design.md) · [Paired measurements](../results/retention/summary.json)

## 08 · When should a creature stop trusting old memories?

After seven good meals, one unexpected injury led a trained brain to discount almost everything it remembered. A welcome surprise after seven injuries barely changed anything. Rapid forgetting helped when many foods changed at once and cost the animal when only two changed. With more training, a brain with both fast and slow signals also learned when to let go.

[Study](modulation.md) · [Design and follow-up](modulation-design.md) · [All fitted networks](../results/modulation/policies/)

## 09 · Can a single injury change how an organism moves?

After a helpful first touch, a creature made contact again in all 10,240 repeat trials. After an injury it did so just once. It even moved away when the object was already retreating. That last result casts doubt on whether it could tell when a collision was coming.

[Evidence and failure cases](approach.md) · [Design](approach-design.md) · [Paired recording](https://26medias.github.io/artificial-life/inspect.html?record=encounter-contact-503.json) · [Controller](../alife/neural/navigation.py) · [Measurements](../results/navigation/evaluation/)

## 10 · What does the organism expect from a new material?

Would one bad meal make you more or less willing to try another food? When exactly two of four foods were safe, injury made a new food more attractive. When foods tended to have similar effects, the same injury made the creature more cautious.

[Study](priors.md) · [Predictions](environment-priors.md) · [State interventions](../alife/experiments/transplants.py) · [All 16 combinations](../results/priors/transplants/)

## 11 · Is memory worth the energy it costs?

Every extra memory slot cost energy. When a food’s effects were predictable, families ended up with more slots. When the next meal was a gamble, they ended up with fewer. Blocking the ability to read those records almost erased the difference.

[Results, replication and controls](capacity.md) · [Design](capacity-design.md) · [Inspect a family](https://26medias.github.io/artificial-life/inspect.html?record=community-503.json) · [Repeat diagnostics](../results/capacity/replication/founders.json)

## 12 · Can a brief internal signal leave a lasting memory?

We gave a creature the internal signals of a copy that had the opposite experience. In some brains this changed what they remembered, even after the signals had passed. One trained brain accounted for most of the effect.

[Study and individual effects](regulation.md) · [Design](regulation-design.md) · [Timed interventions](../alife/analysis/interventions.py) · [Paired results](../results/regulation/summary.json)

## 13 · Can an animal learn to avoid speed itself?

A fast object hurt the animal. A different fast object then prompted withdrawal, while a slow one drew it closer. Flipping its speed reading at the time of touch or sight reversed the choice. It struggled when the rule for what caused injury could change between lives.

[Study](motion.md) · [Design](motion-design.md) · [25 policies and tests of evidence order](../results/motion/) · [Inspect a fast return](https://26medias.github.io/artificial-life/inspect.html?record=motion-fast-601.json)

## 14 · Can two animals learn to communicate by smell?

One animal knew which of two materials helped. A neighbor with the same trained brain could pick the right one from a scent in 99.97% of close encounters. Pair animals trained separately and success fell to 46%. A signal that worked between familiar partners could badly mislead a stranger.

[Study](signaling.md) · [Design and interventions](signaling-design.md) · [All 128 fits](../results/signaling/policies/) · [Per-world actions](../results/signaling/evaluation/)

## 15 · Who keeps paying to leave a scent?

The animals already knew how to leave a useful chemical trace. We let the ability to produce it pass to offspring at an energy cost. After 384 generations, 41.3% retained it with independently chosen parents. Occasionally putting siblings together raised that to 96.2%.

[Study](signal-maintenance.md) · [Design and demographic controls](signal-maintenance-design.md) · [Population histories](../results/maintenance/)

## 16 · Can a useful scent evolve without a lesson in signaling?

We started with random connections and let animals reproduce according to their own energy. After 3,000 generations, a neighbor could often tell which material helped. Pair animals from different populations and performance fell to chance. Even animals raised in isolation sometimes left traces others could use.

[Study](origin.md) · [Design](origin-design.md) · [Rebuild individuals](../examples/inheritance.py) · [Genomes](../results/origin/policies/) · [Choices and releases](../results/origin/evaluation/)

## 17 · Can a creature use its own scent as a reminder?

Even an animal that lives alone can leave something behind and sense it later. We gave one animal the scent readings of a copy with the opposite experience. Swapping the last reading reduced success a little. Swapping the whole history cut it from about 85% to 40%. Animals that had evolved with access to their own scent also left traces a new neighbor could use.

[Pathway comparison](field-memory.md#does-a-private-trace-become-useful-to-a-neighbor) · [Private memory tests](field-memory.md) · [Intervention and factorial design](field-memory-design.md) · [Per-trial data](../results/field-memory/)

## 18 · Does seeing a neighbor help if it can’t see you?

We let each animal’s own survival determine its chance to reproduce. Where a crowd could disrupt a strike, seeing neighbors added 7.4 steps of life when the neighbors could see each other too. Among neighbors without that ability it cost 2.9 steps.

[Study and collision follow-up](dispersal.md) · [Design](dispersal-design.md) · [320 populations](../results/dispersal/policies/) · [Individual sensory interventions](../results/dispersal/focal/)

## 19 · How long can a trace outside the body matter?

Maybe only the newest scent matters because each release prompts another. We exchanged older deposits between two lives while leaving the latest drop and everything inside the animal alone. Successful feeding fell by 21.45 percentage points. Older traces still mattered.

[Study](persistence.md) · [Design](persistence-design.md) · [Population results](../results/persistence/fresh/)

## 20 · Can an internal signal warn of an injury?

We trained one internal signal to predict a benefit and another to predict harm. Exchanging the signals between two animals could reverse how they treated an unfamiliar object. The predictions improved in all eight comparisons, but the animals gained little extra benefit overall.

[Study](appraisal.md) · [Design and engineering pilot](appraisal-design.md) · [40 fitted controllers](../results/appraisal/policies/) · [Paired lives](../results/appraisal/evaluation/)

## 21 · Can a brain trained to eat learn anything about walking?

This brain learned to choose among materials passing by. We put it in a body that could walk. Without further training it often walked back to a place where it had just fed. Blocking the return cost it 12.2 steps of life compared with blocking a different move.

[Study](foraging.md) · [Transfer design](foraging-design.md) · [Four bodies and movement interventions](../results/foraging/)

## 22 · Can a neighbor remind you of your own experience?

An animal tastes something and releases a scent. Only its neighbor can smell it. The neighbor releases a scent in return. When we changed the outgoing message, the first animal’s success fell from 86% to 32% in groups of siblings. Block the reply and the change no longer mattered.

[Study](return.md) · [Directed transmission and selection design](return-design.md) · [All 256 new populations](../results/return-path/fresh/)

## 23 · Why might a creature mistake a stranger for a familiar visitor?

Some creatures responded to a new marking as if they had seen it before. Their memory system let 92.3% of unrelated markings overwrite an earlier association. Changing how it represented markings reduced that to 0.77%. Loose matching could help if many things changed together.

[Study](addressing.md) · [Memory address exchange design](addressing-design.md) · [All transfers](../results/addressing/)

## 24 · Can evolution change what looks familiar?

Animals inherited a trait that affected how closely a sight had to match a memory. Where materials stayed the same, descendants became more selective. Even with empty memories at birth, they lived about ten steps longer in stable surroundings.

[Study](recognition.md) · [Heritable recognition and competition design](recognition-design.md) · [8,960 populations](../results/recognition/) · [Transfer tests](../results/recognition/gardens/)

## 25 · Does withdrawing after injury keep an organism alive?

After an injury, all ten trained brains learned to pull away. But a pursuer can turn too. The same injury signal bought the animal extra time at one pursuit speed and cost it time at another. We needed to measure survival as well as the first dodge.

[Study](pursuer.md) · [Design](pursuer-design.md) · [Recorded worlds and playback](../results/pursuer/) · [Watch one pursuit](https://26medias.github.io/artificial-life/inspect.html?record=pursuit-fast-521.json)

## 26 · Can an individual learn how to use its own body?

Imagine learning to walk, then waking up with the controls reversed. Only 12 of 1,024 animals earned more energy than they spent when they kept all their old movement learning. When those old habits faded by 1% at each step, 1,017 did.

[Study and a failure in the energy ledger](motor-learning.md) · [Design](motor-learning-design.md) · [Private weights, transfers and corrected tests](../results/motor/)

## 27 · Can animals inherit how quickly they forget?

Newborns inherited how quickly their motor learning faded. Each still had to learn to move for itself. Families with reliable motors evolved to keep more of each lesson. Unexpectedly, their descendants also outnumbered the others in direct competition when the motors could reverse.

[Study](learning-ecology.md) · [Design](learning-ecology-design.md) · [3,072 source populations and fresh competitions](../results/learning-ecology/)

## 28 · Can an internal signal regulate when a body should forget?

Two slowly changing signals controlled how quickly a creature forgot earlier movement lessons. Their timing mattered. The animals gained 58.7% more net energy than with the best constant rate. A different brain that learned its own way of remembering did slightly better.

[Study](consolidation.md) · [Design](consolidation-design.md) · [24 regulators and paired replays](../results/consolidation/) · [Inspect one reversal](https://26medias.github.io/artificial-life/inspect.html?record=motor-regulated.json)

## 29 · Would the ability to adjust forgetting spread?

We gave some families a switch that let an already trained network decide when to forget. Where movement controls changed, 1,011 of 1,024 populations with that ability survived, versus 913 with a fixed rate. The ability also spread in direct competition.

[Study](gate-selection.md) · [Design](gate-selection-design.md) · [All 32,768 population runs](../results/gate-selection/)

## 30 · Can individuals learn when to take energy from one another?

Six animals started with a pump that could take or give energy on contact. They had to learn when and how to use it. Later they tried to take energy about half the time at contact and only one time in six with nobody in sight. Delaying the same pump actions usually cost them energy.

[Study and individual differences](exchange.md) · [Design](exchange-design.md) · [Private policies, costs and interventions](../results/exchange/)

## 31 · Can an animal keep a habit when it meets strangers?

We copied an animal and sent the copies to different groups. Even after 512 more decisions, how often one tried to take energy predicted how often the other did. Erasing what they had learned about moving and using their pumps erased the resemblance.

[Study](individuality.md) · [Design](individuality-design.md) · [Replication and all 18,432 pairings](../results/individuality/)

## 32 · Can a useful trait leave the whole population worse off?

A cheap pump for exchanging energy spread among animals that could learn when to use it. Random use lost out at every price. Even at the lowest price a population where everyone had a pump finished smaller than one where nobody had one.

[Study](pump-access.md) · [Design and pilot](pump-access-design.md) · [Rare founders and population records](../results/pump-access/)

## 33 · Can a single early exchange change a later habit?

One animal successfully took energy from a neighbor. In a copy of the world its pump jammed just that once. More than a thousand decisions later the successful copy was still 8.9 percentage points more likely to try again, with little lasting difference in energy gained.

[Study](first-exchange.md) · [Design](first-exchange-design.md) · [All four continuations](../results/first-exchange/)

## 34 · Which lesson should a creature learn from a good meal?

A creature can move and use its energy pump at the same time. If it can update only one skill after each outcome, which one should it choose? A trained network earned 27.5% more early energy than the best fixed lottery. Over a longer life a fixed split did better.

[Study](credit.md) · [Design and pilots](credit-design.md) · [24 regulators and all evaluations](../results/credit/)

## 35 · Does a sensation matter after it leaves short-term memory?

Replace one moment in a three-picture history and it can still change which skill an animal updates three decisions later. Restoring the earlier internal signals removed the effect. A simple rule based on touch and recent pump use sometimes worked just as well.

[Study](credit-memory.md) · [Design](credit-memory-design.md) · [Paired results](../results/credit-memory/) · [Reusable replay tool](../alife/analysis/impulses.py)

## 36 · Can markings tell an animal which neighbors to approach?

Some neighbors regularly gave energy and others took it. Swapping their markings dropped survival from 82.1% to 28.8% compared with swaps within each group. When the neighbors were also learning how to behave, the disguise mattered little.

[Study](markings.md) · [Design](markings-design.md) · [Contact histories and paired continuations](../results/markings/)

## 37 · Can a harmful organism evolve to look inviting?

An animal learned to approach a helpful surface. Over generations, harmful organisms that benefited from contact sometimes evolved similar markings. Their descendants reached the animal in 30.42% of new encounters versus 0.25% without selection for contact. A third of the populations accounted for nearly all the successes.

[Study](resemblance.md) · [Design](resemblance-design.md) · [Selection records and fresh lives](../results/resemblance/)

## 38 · Why did lookalikes evolve in only some populations?

Harmful organisms could gain an advantage by resembling something the animal liked. If children copied their parents’ markings exactly, giving a population four times as long to evolve didn’t help. When children could inherit slightly different markings, the number of successful populations grew from 54 to 88 out of 160 over the same extra generations.

[Study](discovery.md) · [Design](discovery-design.md) · [Ancestry and contact records](../results/discovery/)

## 39 · Does an inviting disguise work in a crowd?

Eight neighbors surrounded an animal. Four could supply energy and four could drain it. A draining neighbor with a marking favored by selection took 34.5% more energy. The animal paid a bigger price in missed opportunities to reach the helpful neighbors.

[Study](crowd.md) · [Design](crowd-design.md) · [World records](../results/crowd/)

## 40 · Can you learn what to eat before your first meal?

A newcomer watched supplies dwindle as another creature ate. We refilled everything and shuffled the sites. The newcomer gave helpful materials a 99.72% chance of being chosen, up from 49.99% with the changes hidden. That borrowed preference became a liability when the two creatures had opposite needs.

[Study](observation.md) · [Design and follow-up](observation-design.md) · [Trained policies and paired observations](../results/observation/) · [Run a comparison](../examples/observation.py)

## 41 · How far can a food preference travel?

Only the first eater could tell which meals helped. Sixteen observers later, the last one still gave those meals a 99% chance of being chosen. Block one observer’s view and the information disappeared, even though the last two eaters still agreed almost perfectly.

[Study](chains.md) · [Design](chains-design.md) · [Measurements](../results/chains/)

## 42 · Would hunted animals stick together in safety?

Both hunter and prey learned to steer by sight. Seeing peers helped the prey survive a short-sighted hunter. Take the hunter away and they lined up beautifully but left wide gaps. They traveled close together on just 4 of 196,608 measured steps.

[Study](hunt.md) · [Design](hunt-design.md) · [Measurements](../results/hunt/) · [Inspect a pursuit](https://26medias.github.io/artificial-life/inspect.html?record=optics-short.json)

## 43 · Does sharing a feeding ground bring animals together?

Passing over the ground exposed food that others could eat. When we replayed the same paths but let each animal use only its own openings, food intake fell 42%. The animals usually stayed close but almost never traveled in the same direction as a group.

[Study](grazing.md) · [Design](grazing-design.md) · [Measurements](../results/grazing/) · [Compare two surfaces](https://26medias.github.io/artificial-life/inspect.html?record=grazing-transfer.json)

## 44 · Can two kinds of grazer live together?

All grazers could feel the ground. Only some could see each other. Worlds that started with both kinds stayed populated longer on average. By the end just 146 of 896 mixed worlds had survivors, and each had lost one kind entirely.

[Study](succession.md) · [Design](succession-design.md) · [Measurements](../results/succession/) · [Inspect a mixed population](https://26medias.github.io/artificial-life/inspect.html?record=succession-mixed.json)

## 45 · Is it the color or the speed that predicts injury?

Two individuals had the same six encounters in a different order. When a familiar surface returned at a new speed, one put its chance of helping at 96%, the other at 1.3%. Past successes taught them which clues to trust. That confidence made a sudden rule change costly.

[Study](evidence.md) · [Design](evidence-design.md) · [Forecasts](../results/evidence/evaluation/) · [Example](../examples/evidence.py)

## 46 · Can we change a decision by swapping what two animals trust?

A familiar material returns at an unfamiliar speed. One animal has learned to trust appearance, the other speed. Trading just four numbers recording how well those clues had predicted past outcomes reversed their choices. Learning what to trust helped in stable worlds and hurt after a sudden change.

[Study](anticipation.md) · [Design](anticipation-design.md) · [Measurements](../results/anticipation/) · [Inspect a score exchange](https://26medias.github.io/artificial-life/inspect.html?record=anticipation-swap.json)

## 47 · When should an animal let go of a memory?

Food suddenly became harmful and hazards became helpful. After the first surprise, a trained network kept just 5% of the influence of earlier contacts, compared with 77% in an unchanged world. On the very next contact it was already back to keeping most of the evidence.

[Study](revision.md) · [Design](revision-design.md) · [Fitted regulators and measurements](../results/revision/) · [Run two lives](../examples/revision.py)

## 48 · Does forgetting still help when the animal picks its own meals?

Once the animal could move, its own choices determined what it got to learn next. Reducing the influence of old contacts after a change cut average injuries from 3.76 to 2.19 over the next 192 steps. A simple pair of fixed memory settings earned the most overall after a change.

[Study](relearning.md) · [Design](relearning-design.md) · [Measurements](../results/relearning/)

## 49 · Which animal learns more from the same experience?

We gave each animal the encounters the other had chosen. The one that changed its mind gradually found more informative encounters. The one that updated immediately learned more from a given set. In their own lives, the two advantages nearly canceled out.

[Study](sampling.md) · [Design](sampling-design.md) · [Measurements](../results/sampling/)

## 50 · Can a changing world favor offspring that forget faster?

Each newborn started with empty memories but inherited how much old evidence should count. After generations in stable worlds, the average weight given to that evidence rose from 50% to 60%. In worlds that swapped help and harm every 128 steps, it fell to 44%.

[Study](seasons.md) · [Design](seasons-design.md) · [Measurements](../results/seasons/)

## 51 · Is that shape coming toward me?

An approaching object and a retreating one can look identical in a snapshot. With four recent views, a stationary creature’s eye ranked the approach as more likely to hit in 94% of pairs. Even four views could be identical when we changed size, distance and speed together.

[Study](looming.md) · [Design](looming-design.md) · [Measurements](../results/looming/) · [Test the two eyes](https://26medias.github.io/artificial-life/vision.html)

## 52 · Can an eye learn where to take a second look?

A small object up close and a large one far away can look identical. Move the eye sideways and they shift by different amounts. An eye trained on close calls picked a view that revealed the greater contact risk in 96% of clear comparisons. A random shift reached 70%.

[Study](aperture.md) · [Design](aperture-design.md) · [Measurements](../results/aperture/) · [Choose a view](https://26medias.github.io/artificial-life/aperture.html)

## 53 · Is one injury enough to learn to dodge?

A surface strikes once and returns from a different direction. Animals that saw four images together escaped 85.9% of direct returns. Those that saw one image at a time escaped 24%. Even the better eye often failed when the second approach came much faster.

[Study](escape.md) · [Design](escape-design.md) · [Measurements](../results/escape/) · [Replay](https://26medias.github.io/artificial-life/inspect.html?record=escape-preview.json)

## 54 · Does a better view of motion help a family survive?

Four founders could process four images together. Four others could only process one at a time. Over 1,000 steps we counted how long each founder and its descendants lived. The first family lost in the trial run but took 57.3% of the total time alive in seven new comparisons.

[Study](competition.md) · [Design](competition-design.md) · [Measurements](../results/competition/)

## 55 · Can a close call affect what an animal does next?

Something that hurt the animal before comes close, then disappears. Even after the sight has faded from its eye, that approach can change how the animal responds to a different object. Some brains became more willing to move and others less. Swapping hormone levels alone changed little on average.

[Study](aftereffect.md) · [Design](aftereffect-design.md) · [Measurements](../results/aftereffect/)

## 56 · Does training with visible neighbors help in a crowd?

We trained animals in crowds where neighbors either reflected light or appeared as dark gaps. Then we let their families compete in both kinds of world. All 21 rematches shifted toward the family trained with visible neighbors when the neighbors became visible.

[Study](residents.md) · [Design](residents-design.md) · [Measurements](../results/residents/) · [Repeated training and both test conditions](specialization.md) · [Follow-up design](specialization-design.md) · [Follow-up measurements](../results/specialization/)

## 57 · Can a good dodge put an animal in harm’s way?

Two animals escaped every head-on return. When the object was already going to miss, one steered straight into it on 503 of 512 passes on one side. The other made the opposite mistake. Six other brains avoided all 6,144 passes.

[Study](passing.md) · [Design](passing-design.md) · [Measurements](../results/passing/) · [Replay](https://26medias.github.io/artificial-life/inspect.html?record=passing-161037.json)

## 58 · Can a smell bring back a visual memory?

An animal saw two materials. Touching one helped and touching the other hurt. Asked to predict the outcome by smell alone, it got 89% right with the material on its own and 65% in a crowd. Changing which sights went with which smells erased the advantage.

[Study](coincidence.md) · [Design](coincidence-design.md) · [Measurements](../results/coincidence/)

## 59 · Can a daytime animal use its memories after dark?

Halfway through life the animal lost its sight. Recognizing familiar materials by smell saved enough injuries to pay for extra movement. If the good materials became harmful at dusk, the same memories cost over five times what they had saved.

[Study](nocturnal.md) · [Design](nocturnal-design.md) · [Measurements](../results/nocturnal/) · [Replay](https://26medias.github.io/artificial-life/inspect.html?record=nocturnal-dusk.json)

## 60 · Can each animal learn how its own nose is wired?

Each newborn received smell signals in a different order. After seeing and smelling 64 scenes, the animals used odor to recall the outcome of a visual encounter 67.5% of the time. Giving them the same sights and smells at mismatched times reduced that to 50.4%, about a coin toss.

[Study](rewiring.md) · [Design](calibration-design.md) · [Measurements](../results/rewiring/)

## 61 · Can a moving animal teach itself to recognize smells?

An animal had just 48 daylight steps to connect what it smelled with what it saw. Keeping the connections it formed paid off in the dark for each brain we tested again. Learning five times faster left every one worse off than having no connection.

[Study](twilight.md) · [Design](twilight-design.md) · [Exchange materials and paths](donors.md) · [Measurements](../results/twilight/) · [Run the example](../examples/branch_senses.py)

## 62 · Can animals form an apparent flock without ever meeting?

Three animals were more likely to travel together when they could see straight through one another. We could even put animals in separate worlds and still see them line up if the same materials drifted past. Overlaying paths from unrelated worlds broke the illusion.

[Study](neighbors.md) · [Design](neighbors-design.md) · [Independent-world control](overlays-design.md) · [Measurements](../results/neighbors/) · [Inspect a trio](https://26medias.github.io/artificial-life/inspect.html?record=overlays.json)

## 63 · Does learning to connect sight and smell help a family survive?

By nightfall, animals could often tell by smell whether a familiar material would hurt. In a crowd, families with that ability lost ground to rivals lacking it. Over eight nights they accounted for just 46.5% of the total time alive.

[Study](daylight.md) · [Design](daylight-design.md) · [Test the map and the contact records separately](daylight-probe-design.md) · [Change the movement price after dark](night-cost.md) · [Measurements](../results/daylight/)

## 64 · Can an animal learn when to trust its nose?

Two parts of the brain proposed a move. Only one used the link between sights and smells. A network learned to give that proposal 60% of the say during direct approaches and 14% in a crowd. This was useful until familiar materials switched from helpful to harmful.

[Study](arbitration.md) · [Training and tests](arbitration-design.md) · [Competition](inherited-arbitration-design.md) · [Memory](arbitration-memory-design.md) · [Measurements](../results/arbitration/) · [Replay](https://26medias.github.io/artificial-life/inspect.html?record=arbitration-injury.json)

## 65 · What makes a flock form?

We selected groups of 14 for surviving hunger, pursuit or both. Only the combination produced frequent close travel, on 53.65% of steps in a separate test with the hunter gone. Scrambling the motion of neighbors broke up the flocks. Other groups survived about as long without seeing neighbors, so the survival value of flocking is still open.

[Study](pressures.md) · [Design](pressures-design.md) · [Apparent turn design](apparent-turn-design.md) · [Measurements](../results/pressures/) · [Replay](https://26medias.github.io/artificial-life/inspect.html?record=surface-peers.json)

## 66 · Can an animal discover a use for a loose object?

A rough disk scraped food out of the ground. With only a choice of which way to turn, animals pushed the disk and ate along its trail. Replaying the same paths with scraping disabled cut intake from 13.02 to 2.88 units. Some untrained brains could already push effectively.

[Study](abrasion.md) · [Design](abrasion-design.md) · [First generation comparison](first-draw-design.md) · [Measurements](../results/abrasion/) · [Watch a push](https://26medias.github.io/artificial-life/inspect.html?record=surface-disk.json)

## 67 · Is a useful habit hard to give up?

An animal could switch between two ways of steering. One was good at pushing a disk. Once the disk started exposing food, it took just two feeding periods on average for pushing to become the favorite. When scraping stopped working, it took 34 periods to lose that preference.

[Study](bouts.md) · [Design](bouts-design.md) · [Measurements](../results/bouts/) · [Run a branch](../FRAMEWORK.md#learn-when-to-use-an-inherited-motor)

## 68 · Can a rule learned by a stationary feeder guide a moving animal?

We trained a network to choose a feeding valve, then gave it a choice of steering skills instead. All it knew was what it had tried and how much it ate. A simple version beat the best fixed skill by 3.85 food units. A version with longer-lasting internal signals did worse.

[Study](transfer-choice.md) · [Transfer design](transfer-choice-design.md) · [Trial design](trial-choice-design.md) · [Measurements](../results/transfer-choice/) · [Replay](https://26medias.github.io/artificial-life/inspect.html?record=choice-report.json)

## 69 · How would you know it’s time to try something new?

When a familiar way of feeding stopped working, nearly every animal tried the alternative within twelve decisions. When an unused skill quietly became more useful, the chance of trying it barely changed. Your current meal can tell you what went wrong, but give no hint of what you’re missing.

[Study](departure.md) · [Design](departure-design.md) · [Measurements](../results/departure/) · [Compute a first switch](../FRAMEWORK.md#predict-the-first-departure-from-a-routine)

## 70 · Can one founder introduce a way of traveling into a population?

Some families could see their neighbors while others had adapted to moving without that view. Starting with half the population, sighted families gained ground. Start with one sighted founder among thirteen rivals and its family’s average share of time alive fell from 7.14% to 5.80%.

[Study](mixed-travel.md) · [Design](mixed-travel-design.md) · [Measurements](../results/mixed-travel/) · [Replay](https://26medias.github.io/artificial-life/inspect.html?record=mixed-travel.json)

## 71 · Can evolution favor trying a poor option again?

A stationary animal could feed through either of two filters. In worlds where a poor filter could quietly improve, 92% of descendants tried it again within twelve decisions. In stable worlds only 29% did. The original founders explored even more, but hardly changed their next choice after a rich meal.

[Study](prospecting.md) · [Design](prospecting-design.md) · [Newborns and measurements](../results/prospecting/) · [Inherit a choice circuit](../FRAMEWORK.md#give-each-body-its-own-rule-for-choosing-a-motor)

## 72 · Does seeing others help most when they can see you too?

We gave just one family its view of its neighbors back. Its members gained a combined 338 steps of life when other families could also see them, compared with just 55 when they couldn’t. The benefit spread across the community, so the family gained little ground on its rivals.

[Study](companions.md) · [Design](companions-design.md) · [Measurements](../results/companions/)

## 73 · Could a stationary feeder teach a moving animal to explore?

We transplanted a circuit that had evolved to choose between two feeding filters. Now it chose between two ways of steering. Circuits from worlds where a poor option could improve earned 19.36 more food units after a new opportunity appeared. Doubling the reading on the food sensor erased the advantage.

[Study](mobile-trials.md) · [Design](mobile-trials-design.md) · [Measurements](../results/mobile-trials/) · [Newborn circuits](../results/prospecting/cohorts/)

## 74 · Do the families that survive longest flock more?

Each founder had its own way of steering. Children inherited it with small changes. On fresh ground the surviving families lived longer and traveled together less often than random families of the same sizes. Comparing them with the original unrelated founders alone would have suggested the opposite about flocking.

[Study](turnover.md) · [Design](turnover-design.md) · [Measurements](../results/turnover/)

## 75 · Are animals following each other’s tracks to find food?

Grazers opened the ground as they moved. With a hunter present, 40% of the food they ate depended on openings made earlier by others. Seeing neighbors move accurately helped survival, but we found little evidence that it helped individuals find fresh tracks.

[Study](openings.md) · [Design](openings-design.md) · [Measurements](../results/openings/)

## 76 · Can an animal tell how big a meal really is?

Suppose the food sensor suddenly reports twice as much for the same meal. Judging meals against a personal running average helped moving animals gain 19.42 food units when the scale changed. With an accurate sensor it cost 10.89 units. Stationary feeders faced the same tradeoff.

[Study](relative-intake.md) · [Design](relative-intake-design.md) · [Measurements](../results/relative-intake/) · [Use the receptor](../FRAMEWORK.md#adapt-a-private-feedback-scale)

## 77 · Which memory tells a creature to dodge?

One animal got hurt. Its twin had a good meal instead. Giving the fed twin just the injury record was enough for it to escape 88.5% of returning threats. Giving it all the other internal changes together produced no escapes. The memory still worked after 96 quiet steps.

[Study](recall.md) · [Design](recall-design.md) · [Measurements](../results/recall/) · [Exchange the record](https://26medias.github.io/artificial-life/inspect.html?record=recall.json)

## 78 · Would you eat something dangerous to avoid starving?

A stationary animal could open one of two inlets or wait. Every meal gave energy, but some caused injuries too. Animals that could sense both hunger and damage survived about three steps longer in a 48-step current. The best survival came when internal signals could change quickly.

[Study](hunger.md) · [Design](hunger-design.md) · [Measurements](../results/hunger/) · [Body and receptor](../FRAMEWORK.md#sense-two-competing-needs)

## 79 · Can equally successful brains disagree about taking risks?

We let hunger build until waiting another step would be fatal. Five of seven brains usually took a meal that had hurt them before. Two almost always refused it. We could barely tell them apart by average lifespan alone.

[Study](need.md) · [Design](need-design.md) · [Measurements](../results/need/) · [Survival accounting](../FRAMEWORK.md#bound-the-time-lost-to-decisions)

## 80 · Can a stationary feeder’s brain guide a moving body?

We took a brain trained to open two feeding inlets and let it move a body with four feeding tips. Knowing its own energy and condition bought it nearly twelve extra steps of life. Remembering old meals helped while moving, yet hurt when the body was stuck in place.

[Study](roaming.md) · [Design](roaming-design.md) · [Measurements](../results/roaming/) · [Let Nori walk](https://26medias.github.io/artificial-life/bloom.html) · [Replay](https://26medias.github.io/artificial-life/inspect.html?record=roaming.json)

## 81 · Can remembering a safe meal lead to starvation?

A stationary feeder kept returning to a harmless patch faster than the food grew back. At one refill rate, 37% starved after a string of safe meals in one spot. Block the memory and that fell to 0.1%. Moving fresh food past the feeder eliminated these deaths.

[Study](depletion.md) · [Design](depletion-design.md) · [Measurements](../results/depletion/) · [Change a single decision](https://26medias.github.io/artificial-life/bloom.html?step=5#fork)

## 82 · Is it easier to travel with copies of yourself than with relatives?

We made groups of 14 identical copies and groups of relatives whose steering differed a little. The copies traveled together on 4.61% of steps, the relatives on 2.81%. In a separate hunt the copies lived about one step longer.

[Study](relatives.md) · [Design](relatives-design.md) · [Measurements](../results/relatives/) · [Source populations](turnover.md)

## 83 · Can an animal learn to break a feeding habit?

A stationary animal learned to repeat fewer commands and lived 7.34 steps longer on slowly replenishing ground. We changed the body so that each command also carried it to a new place. Now the same kind of learning cost 4.07 steps.

[Study](motor-history.md) · [Design](motor-history-design.md) · [Measurements](../results/motor-history/)

## 84 · Can selection switch on learning?

We gave every founder a way to learn from its movements but set the learning rate to zero. Descendants could inherit a different rate. More stationary populations lasted when the rate could affect behavior, about 70% versus 56%. Among moving populations the outcome went the other way.

[Study](brood.md) · [Design](brood-design.md) · [Measurements](../results/brood/)

## 85 · Do offspring live longer with an inherited tendency to learn?

Learning had helped stationary populations persist. We took 6,918 samples from those populations and tested newborns alone on fresh ground. Switching off the inherited ability to adjust movement gave them almost seven more steps of life on average.

[Study](offspring.md) · [Design](offspring-design.md) · [Measurements](../results/offspring/)

## 86 · Can shorter-lived parents provide for more young?

Each offspring cost the parent some of both its reserves. Even alone, learners could pay for more offspring despite living 8.53 steps less. With eleven competitors they could pay for 3.94 offspring on average, up from 2.71. The young left immediately, so we don’t know how many would survive.

[Study](fecundity.md) · [Design](fecundity-design.md) · [Measurements](../results/fecundity/)

## 87 · Can evolution change what counts as a reward?

Giving resources to a newborn leaves the parent poorer. A parent that learns from changes in its own reserves could treat that loss as a reason to avoid its last action. In all 16 comparisons, selection favored an inherited adjustment that offset the loss. The effect on births was uncertain.

[Study](valuation.md) · [Design](valuation-design.md) · [Measurements](../results/valuation/)

## 88 · Can hunger make a moving animal risk another injury?

An animal touched a material that gave energy but also hurt. When it returned, a hungry copy made contact in 84% of trials and a badly injured copy in 9%. Even after allowing for hunger’s effect on safe meals, a large gap remained. Hiding the earlier contact record from steering almost erased it.

[Study](risk.md) · [Design](risk-design.md) · [Watch the split](https://26medias.github.io/artificial-life/inspect.html?record=risk.json&tick=11) · [Measurements and fitted weights](../results/risk/)

## 89 · How long does a creature keep acting hungry after a meal?

We restored two animals to the same health and energy. The one that had been hungry was still more likely to risk an injury than the one that had been weak. The gap shrank from 15 percentage points to just over one in three steps. Swapping four internal signals swapped the remaining choices.

[Study](after-hunger.md) · [Design](after-hunger-design.md) · [Measurements](../results/after-hunger/)

## 90 · Can an animal that dodges danger also find food?

During training, objects regularly came toward the animal. Now the food stayed still. With sight, 32% of animals reached a meal compared with 20% without it. Even with sight, 93% ended up starving.

[Study](scatter.md) · [Design](scatter-design.md) · [Measurements](../results/scatter/)

## 91 · Can a family benefit from the way its ancestors valued a meal?

Families differed in how they learned from the resources spent on a newborn. An inherited adjustment to that cost made little clear difference in a fresh contest. Ignoring gains and losses of energy made a much larger difference for stationary families than for ones that could move.

[Study](lineage-test.md) · [Design](lineage-test-design.md) · [Measurements](../results/lineage-test/)

## 92 · Can internal signals change the lesson learned from a meal?

Parents could pass on connections between slow internal signals and the value the animal gave an outcome. With food supply alternating, these connections changed the feedback for 95% of actions eligible for learning. We couldn’t tell whether this common change helped families win new contests.

[Study](revaluation.md) · [Design](revaluation-design.md) · [Measurements](../results/revaluation/)

## 93 · Is it harder to share food or to see the competition?

Eight animals trained to live alone now shared a world. We could let their neighbors eat the same food while keeping them invisible. Having to share cost 1.66 steps of life on average. Seeing the neighbors too cost another 0.31 steps.

[Study](visible-rivals.md) · [Design](visible-rivals-design.md) · [Measurements](../results/visible-rivals/)

## 94 · Can an animal learn a route before it gets hungry?

An animal explored on a full stomach. Then we emptied one of its two food stores. On a grid where every place felt different it found the right food in six moves almost 99% of the time. Repeat four textures across the grid and success fell to about 25%. We provided the planner. The animal built the memories.

[Study](routes.md) · [Design](routes-design.md) · [Inspect a decision](https://26medias.github.io/artificial-life/routes.html) · [Fitted encoders, paths and estimates](../results/routes/)

## 95 · Can remembering how you arrived make you forget where you are?

On a network where several places felt alike, remembering the last move helped an animal tell them apart. On a grid where every place already felt different, the same trick split a single place into many memories. Success in finding food fell from 99% to 31%.

[Study](context.md) · [Design](context-design.md) · [Measurements](../results/context/)

## 96 · Can an animal tell which kind of memory will help it navigate?

Three memories kept different details about the same journey. We let a network choose among them by checking how well they predicted the next sensation. It found a meal in 55.51% of tests. Always using the simplest memory did a little better in all twelve training runs.

[Study](forecast-choice.md) · [Design](forecast-choice-design.md) · [Measurements](../results/forecast-choice/)

## 97 · Can an animal learn from meals which route memory to use?

When an animal needs two foods, a familiar route can keep leading it to the same one. We measured how full the emptier store stayed. Learning which memory to consult lifted it from 40.10% with random choices to 40.89%. Sticking with the best single kind of memory reached 44.51%.

[Study](sustenance.md) · [Design](sustenance-design.md) · [Remove a learned preference](../examples/branch_memory.py) · [Measurements](../results/sustenance/)

## 98 · Can an animal learn when to leave a familiar route?

We let animals choose when to explore at random. On a grid of distinct places, following their own schedule kept the emptier of two food stores 59% full on average. Giving them each other’s schedules dropped that to 55%. A simple one-in-four chance of exploring reached 61%.

[Study](exploration.md) · [Design](exploration-design.md) · [Measurements](../results/exploration/)

## 99 · Can an animal find food again when it can land anywhere?

We moved a brain from a grid into open space and added small disturbances to each movement. All 1,056 animals in the test reached both foods. Yet in the second half of life they had something left in both stores only 7.8% of the time. Finding a meal once was the easy part.

[Study](wayfinding.md) · [Design](wayfinding-design.md) · [Measurements](../results/wayfinding/)

## 100 · Can animals use their own footsteps to find the way back?

Each animal kept a rough running total of how far it had moved in each direction since eating. That kept its emptier store about four times as full. Yet nine of eleven brains tended to move away from where they last ate the food they needed more. How were they managing to eat?

[Study](odometry.md) · [Design](odometry-design.md) · [Measurements](../results/odometry/)

## 101 · Can a creature learn what to avoid by watching a neighbor get hurt?

An observer watched two unfamiliar materials touch other bodies. Offered one itself, it was 96% likely to open its mouth if the recipient stayed intact and only 3% if the recipient was hurt. Move the earlier paths just a little sideways and most of the difference disappeared.

[Run the observers](https://26medias.github.io/artificial-life/witness.html) · [Study](witness.md) · [Design](witness-design.md) · [Measurements](../results/witness/)

## 102 · Did the animal go back to the same meal?

Imagine wallpaper covered in identical orchards. You could keep walking straight and find the same kind of fruit again. In a repeating landscape, 83% of later meals came from a different physical copy. Removing all but the nearest sources left animals with much less in reserve.

[Study](tiles.md) · [Design](tiles-design.md) · [Measurements](../results/tiles/)

## 103 · Can an eye connect a meal with an injury a little to the side?

An object crossed one part of the observer’s eye. When it hurt another animal, that animal dimmed on a neighboring part. A brain able to compare nearby readings was much more likely to accept the object after a safe meal. A brain comparing each direction only with itself barely distinguished the outcomes.

[Study](neighborhood.md) · [Design](neighborhood-design.md) · [Measurements](../results/neighborhood/)

## 104 · What if there’s only one place to get each food?

Training animals where food sources repeated had let them get away with traveling straight. We trained the same kinds of brains with a single source of each nutrient instead. On new open ground their emptier store rose from 1.19% to 44.13% full. All eleven pairs improved.

[Study](homing.md) · [Design](homing-design.md) · [Measurements](../results/homing/)

## 105 · Can a newborn avoid something that hurt its ancestors?

Before tasting anything, vulnerable newborns showed a small inherited tendency to touch materials that had been safe for their ancestors. The difference was still visible in fresh worlds. One encounter in their own lives could reverse it.

[Study](disposition.md) · [Design](disposition-design.md) · [Control check](disposition-check.md) · [Measurements](../results/disposition/) · [Replication](../results/disposition-check/)

## 106 · Does an inherited response help a family compete on familiar ground?

Two families competed for the same food. One inherited a tendency to approach certain colors. Its rival had those connections switched off. When we reversed which foods caused injuries, the first family lost about three percentage points of its share of time alive. The result repeated in new worlds. A comparison with families raised on unpredictable food left the explanation open.

[Study](home-ground.md) · [Design and replication plan](home-ground-design.md) · [Contests](../results/home-ground/) · [Fresh worlds](../results/home-ground-repeat/)

## 107 · Does a creature recognize who fed it?

Two visitors returned from opposite sides. One had fed the creature and one had hurt it. The original feeder reached it first in 78% of trials. Swap the visitors’ appearances and that dropped to 15%. An animal can appear to recognize an individual while relying heavily on how they look.

[Study](visitors.md) · [Design](visitors-design.md) · [Measurements](../results/visitors/) · [Use in another simulation](../HOSTING.md)

## 108 · Can hunger change which place an animal revisits?

A creature has eaten two different foods in two places. When we changed which food it needed, six of eleven brains changed where they went. The others kept going straight. With the two sites to either side instead, all five could steer according to need.

[Study](sites.md) · [Design](sites-design.md) · [Measurements](../results/sites/) · [Run on another agent](../PROBES.md)

## 109 · Does a navigator need help keeping track of its steps?

One animal found both foods in thirteen moves. Another took 550 moves to find its first meal, then ate 45 more times. Which brain kept both stores from running empty? Across eleven comparisons the best results came from tracking **direction as well as distance** since a meal. We built the movement record into that brain. Training taught it how to use the record.

[Study](comparators.md) · [Design](comparators-design.md) · [Measurements](../results/comparators/)

## 110 · Can incoming motion hide a learned ability to respond to need?

Two hungry copies of a creature keep going straight. Bring them in from the side and they turn toward different places. In 24 new brains, changing one reading of the last movement had nearly as much effect as changing the route itself. One brain did worse from the side.

[Study](heading.md) · [Design](heading-design.md) · [Measurements](../results/heading/)

## 111 · Will a change of need redirect an unprompted trip?

A creature just left one food and is heading for another. Swap its nutrient levels and it often keeps going. Hiding the last step for one choice raised correct first meals after the surprise from 41% to 85% on a plane. On ordinary trips it hurt all 24 brains.

[Study](diversion.md) · [Design](diversion-design.md) · [Measurements](../results/diversion/)

## 112 · Would a parent's warning help a newborn?

We copied a parent's last bite warning into a newborn. When the same color could still bite, 5.64% were bitten with the warning, down from 15.29% without it. When danger changed color, the warning made things worse. We supplied the warning by hand. Most newborns avoided a bite either way.

[Study](warnings.md) · [Design](warnings-design.md) · [Watch Pebble](https://26medias.github.io/artificial-life/colony.html) · [Measurements](../results/warnings/)

## 113 · When does a bite memory matter?

We hid a bite warning for one second. Across seven other trained brains, 50.8% escaped on average when the gap came while the biter aimed. Only 34.2% escaped when it came as the charge started. One brain never escaped even with the warning. [Try the same sight with a different memory](https://26medias.github.io/artificial-life/brain.html#measurements).

[Study](timing.md) · [Design](timing-design.md) · [Measurements](../results/timing/)

## 114 · Will a hungry creature approach a visitor that hurt it?

Imagine you are a light in a pond. You can feed a swimmer or sting it. When you came back to the one you stung, it never reached you at 65% energy. At 22% it reached you in 939 of 1,792 returns. How much did it remember? In every one of those 939 cases its twin, which you had fed, reached you sooner. We noticed the arrival times after the main test.

[Study](firefly.md) · [Design](firefly-design.md) · [Be the visitor](https://26medias.github.io/artificial-life/vivarium.html?firefly=Pip) · [Measurements](../results/firefly/)

## 115 · Do more arms help, or just more ways to choose a meal?

A four-arm feeder with two ways to use each arm has almost the same initial chance of eating as a feeder with eight arms. On ground where meals take time to regrow, the eight-arm animal lives 6.19 steps longer. When it can walk to each meal, the advantage falls to 0.97 steps.

[Study](arms.md) · [Design](arms-design.md) · [Build a creature](https://26medias.github.io/artificial-life/build.html?arms=11111111) · [Measurements](../results/arms/)

## 116 · Can a useful body shape become a trap for its descendants?

Opposite arms let a creature move back and forth between two meals. If the food grows back too slowly, the same trip can leave it starving. We gave longer-lived animals more chances to pass on their arm angle. After 24 generations, straight bodies made up 39.0% of descendants with fast regrowth and 3.4% with slow regrowth. Carry the food across the ground and that share rose to 34.7%, even though the food still grew back slowly.

[Study](angles.md) · [Design](angles-design.md) · [Follow the families](https://26medias.github.io/artificial-life/lineage.html#families) · [Measurements](../results/angles/)

## 117 · Can a reliable detour hide a one-sided habit?

Bean smells a berry through wood. To eat, the beetle has to turn away from the smell, walk around the end of the log and come back. We trained 24 new brains on meals alone. Every one got around every ordinary barrier. Then we made just one log too long to follow. With their usual route open they found 12,288 meals. When only the other route was short they found none.

[Study](detours.md) · [Design](detours-design.md) · [Move the logs](https://26medias.github.io/artificial-life/detour.html) · [Measurements](../results/detours/)

## 118 · Can a beetle change an old habit after a failed trip?

How many failed walks does it take to stop following a familiar path? Hazel needs one. Give the brain a false report of dinner and it takes another. Across 24 new pairs, beetles that experienced occasional changes in training found 62% of meals on the three retries after a route swap, compared with 33% for those trained on steady ground. Leave the logs alone and the advantage reverses. Five apparent winners got the very same meals with their memory erased.

[Study](return-trips.md) · [Design](return-trips-design.md) · [Try again](https://26medias.github.io/artificial-life/again.html) · [Measurements](../results/return-trips/)

## 119 · Does longer training make a bite warning more useful?

Halfway through training, all 1,792 swimmers in a controlled test escaped a returning predator. So did every copy that had forgotten the bite. By the end, removing the warning cost 497 escapes. Of seven brains that scored better after more training, two depended more on the warning, three depended less and two showed no change.

[Study](swimming.md) · [Design](swimming-design.md) · [Rewind training](https://26medias.github.io/artificial-life/brain.html#training) · [Measurements](../results/swimming/)

## 120 · Can four quiet seconds change a life?

A swimmer escapes in all 256 tests. Give its brain four quiet seconds before the first encounter, leave the body still and repeat. Only 35 escape. We replace just one of four internal signals when the predator returns. All 256 escape again. Seven other brains escaped every time, even after the wait.

[Study](second-chances.md) · [Design](second-chances-design.md) · [Test a signal](https://26medias.github.io/artificial-life/brain.html#signals) · [Measurements](../results/second-chances/)

## 121 · Can a neighbor change a response without blocking the view?

The same three parts of Pip’s eye see the biter. Move just the blue swimmer and Pip’s request swings from toward the jaws to away from them. In all seven other trained brains, the returning predator had a smaller effect on steering with a visible neighbor than alone. Moving the neighbor farther aside increased the effect in four brains and reduced it in three.

[Study](line-of-sight.md) · [Design](line-of-sight-design.md) · [Move Moss](https://26medias.github.io/artificial-life/vivarium.html?eye=0) · [Measurements](../results/line-of-sight/)

## 122 · Who gets bitten if we warn the second swimmer?

Give one animal a warning and a different animal gets bitten. In 8,960 paired chases, warnings spared the newcomer 320 bites overall. The original swimmer took 193 extra bites. One of the seven trained brains accounted for almost the entire increase. Four brains helped the newcomer on average and three made things worse.

[Study](two-swimmers.md) · [Design](two-swimmers-design.md) · [Run both chases](https://26medias.github.io/artificial-life/vivarium.html?chase=12) · [Measurements](../results/two-swimmers/)

## 123 · Would a warning help the first baby in a family?

We waited for a family’s first birth and gave one copy of the baby its parent’s bite memory. In 1,609 families, 962 babies finished the next attack alive and unbitten with the warning, up from 635. In 61 families the bite moved from baby to parent. All seven trained brains helped more babies than they hurt. In our earlier test, where we chose where to place the second swimmer, only four did.

[Study](firstborn.md) · [Design](firstborn-design.md) · [Meet the family](https://26medias.github.io/artificial-life/vivarium.html?family=Dew) · [Measurements](../results/firstborn/)
