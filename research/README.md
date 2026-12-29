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

You can [try removing a bite memory yourself](../POND.md). The pond is an illustration with one trained brain. The four reports above describe separate experiments, with different brains and different tests.

## Pick a question

| If you’re curious about… | Start here | Then try to rule out an easier explanation |
| --- | --- | --- |
| Growing up | [Can an animal learn how to steer its own body?](motor-learning.md) | Reverse the controls. Does remembering the old way make things worse? |
| Flocking | [Can a group learn to move together?](pressures.md) | [Let families compete.](turnover.md) Do the ones that survive longest still flock? |
| Senses | [Can something seen in daylight help in darkness?](rewiring.md) | [Change the crowd.](arbitration.md) When does smell become misleading? |
| Inheritance | [What can a newborn avoid before its first injury?](disposition.md) | Compare copies with different inherited connections and no personal memories. |
| Navigation | [Does another meal mean an animal remembered a place?](tiles.md) | [Move the point of arrival.](sites.md) Can it change course when it needs a different food? |

## How to read the notebook

The numbers track questions in the order we asked them. A **design** records what we planned to test. A **study** explains what happened, including failures. **Measurements** are the saved numbers behind it. A **replay** shows one life. A study with no results yet is an open question.

Some tasks use rules we wrote by hand. Others use brains trained before the test, changes during an individual’s life, or inherited differences that spread over generations. A result about one kind of learning may say very little about the others. [How to read the numbers](../GLOSSARY.md#numbers) explains why thousands of encounters with one brain still count as one trained brain.

[Research context](../RESEARCH.md) · [Mission](../MISSION.md) · [Framework guide](../FRAMEWORK.md) · Earlier prototypes on [conditioning](../METHODS.md) and [reversal learning](../REVERSAL.md)

## 01 · Can the same lifecycle support unlike bodies and worlds?

Can a rooted organism and a mobile one share the same simulation? We gave each a way to sense nearby resources and a body that could use them. The same simple rule worked on a flat surface, in a volume and on a network of connected places. We supplied that rule. This first test checks whether we can swap bodies and worlds.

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

## 02 · What survives sensory compression?

An encoder compresses each ray from 12 measurements to eight values. The mean squared error on synthetic test scenes was 0.00147, compared with 0.00462 for PCA. In crowded dim worlds, resource intake under a fixed response came within 0.7% of raw sensing even as the decoder missed 84.5% of close approaches. We varied material properties while exactly preserving trajectories, then tested unlabeled calibration across five training seeds. More varied experience helped transfer but did not make aggregate reconstruction accuracy a reliable proxy for preserving motion cues.

[Study, assumptions and reproduction commands](perception.md) · [Reference sensor](../alife/retina.py) · [Calibration results](../results/calibration.json)

## 03 · Can a private experience change a later choice?

In a contextual sampling task, the same material can have opposite effects across worlds and within a life. Five matched training seeds favor the modular policy over a recurrent baseline with the same experience and nearly identical trainable parameter count. The modular model has substantially more private memory. Blocking episodic recall drops its score from 0.591 to 0.401. Suppressing endocrine drive has very little effect in this task. Neither design preserves a strong preference through 64 unrelated contacts.

[Study and limitations](adaptation.md) · [Evaluation results](../results/adaptation/learning.json) · [Branch a life at a single contact](../examples/experience.py)

## 04 · How far do the controllers transfer?

The same trained parameters operate on a fixed array of probes, mobile 2D and 3D bodies and a body with inertia. Frozen policies retain private learning on persistent materials. Changing receptor placement alone more than doubled net benefit for the inertial body. The same controller can support a persistent population or go extinct depending on access to replenishing stores.

[Spatial transfer, controls and survival](mosaic.md) · [Physical environment](../alife/habitats/mosaic.py) · [Population outcomes](../results/mosaic/lives.json)

## 05 · Can selection tune a receptor to its body?

An inherited scalar controls the position of an organism's sensor array. Purely ecological competition changes the distribution of this trait over roughly 19 generations. When final genomes start with fresh memories and new environments, they improve at home but lose that advantage when transferred to the other motor. Most controls go extinct at the lower resource level. The repeat with more resources allows a paired comparison in almost every world.

[Experiment, redraw control and common gardens](inheritance.md) · [Population records](../results/inheritance/) · [Recompute paired effects](../tools/inheritance_report.py)

## 06 · Is coordinated movement a survival strategy?

Groups selected for time alive under direct attack reached mean polarization of 0.942 without an attacker, while spacing increased. Disrupting observed motion largely eliminated the coordination. An independent controller optimized with transparent peers survived 3.3 fewer ticks out of 192. When strikes could miss in a crowd, selection favored tight clusters with little agreement in direction. Those groups survived seven fewer ticks than the transparent-peer control. In 8,192 new worlds per fit, a lone peer-aware individual lost 8.9 ticks against transparent peers under direct attack. The difference fell near zero when neighbors continued to block sight for the controls.

[Findings and follow-ups](coordination.md) · [Design](collective.md) · [Replay the recorded worlds](https://26medias.github.io/artificial-life/inspect.html) · [Search histories](../results/collective/search/)

## 07 · How much experience can a private memory preserve?

The same learned weights and 870 bytes of private state retained a strong preference after 64 contacts with three recurring distractors when writes updated matching cues. With 64 distinct distractors, the five-entry memory forgot. Keeping 80 records without discounting resolved much of that problem but also prolonged dangerous preferences after a reversal. A 16-entry store that updates close matches had the highest mean score of the ten tested configurations in the changing 24-material world.

[Results and caveats](retention.md) · [Design](retention-design.md) · [Paired measurements](../results/retention/summary.json)

## 08 · Can a learned internal signal regulate memory?

An added network learned to discount older evidence after a surprising injury. The reverse surprise had little effect. On unseen 48-step lives with possible changes at different times, an immediate signal reached .505 net benefit per decision, a leaky signal .462 and calibrated constant decay .452. Replaying another individual's response at the same time erased the immediate controller's advantage. The rule was costly if only two materials changed.

With four times as much training and four learned rate parameters, the regulator recovered the primary gap. A separate intervention verified contributions from both rapid and slowly decaying levels. These gains depended on how often many cues changed together.

[Study](modulation.md) · [Design and follow-up](modulation-design.md) · [All fitted networks](../results/modulation/policies/)

## 09 · Can a single injury change how an organism moves?

In an identical scene with a familiar moving surface, the hybrid made contact in 10,240 of 10,240 trials after benefit and just one after injury. The initial response was active withdrawal and sideways movement. There was a similar response to a receding surface. Without forced exposure, 41% of hybrid lives escaped injury. Increasing material diversity, reversing consequences or removing directed approaches reduced return substantially.

[Evidence and failure cases](approach.md) · [Paired recording](https://26medias.github.io/artificial-life/inspect.html?record=encounter-contact-503.json) · [Controller](../alife/neural/navigation.py) · [Measurements](../results/navigation/evaluation/)

## 10 · What does the organism expect from a new material?

A single injury made an unfamiliar surface attractive when exactly two of four materials helped. Training with independently assigned effects almost eliminated the contrast. Training with effects that tended to agree reversed it. Crossing individual memory components between two histories showed distinct contributions from recurrent and associative state. When we held the order of outcomes fixed and varied how many distinct materials produced them, the responses were inconsistent across orders.

[Study](priors.md) · [Predictions](environment-priors.md) · [State interventions](../alife/experiments/transplants.py) · [All 16 combinations](../results/priors/transplants/)

## 11 · Can competition select for memory capacity?

With a fee per available entry, inherited memory capacity rose from four to 4.63 in worlds with reliable consequences and fell to 2.76 with independent consequences. The paired difference was 1.88 entries and fell to .02 with retrieval disabled. A neutral marker shifted unexpectedly in the first experiment. In 512 fresh worlds per policy the memory gap replicated at 1.87 and the marker difference fell from .36 to .04. A separate focal intervention found larger surviving families with four entries than with zero only in the predictable habitat, on average.

[Results, replication and controls](capacity.md) · [Design](capacity-design.md) · [Inspect a family](https://26medias.github.io/artificial-life/inspect.html?record=community-503.json) · [Repeat diagnostics](../results/capacity/replication/founders.json)

## 12 · Does a regulatory signal carry a memory or help form it?

Suppressing all regulatory drive and replaying the wrong individual's experience had very different consequences. Among balanced hybrid fits the average change in response to a novel material was .615 under continuous suppression and .203 under opposite replay. Most of the latter effect came from one fit. Transferring only the recurrent state formed under the wrong signals largely reproduced that change.

[Study and individual effects](regulation.md) · [Design](regulation-design.md) · [Timed interventions](../alife/analysis/interventions.py) · [Paired results](../results/regulation/summary.json)

## 13 · Which property of a moving surface predicts injury?

A shared speed measurement at sight and contact let a body change direction after one injury. Reflecting either reading alone reversed its decisions. When the predictive property could change between lives, a positive average concealed failure under one of the two laws.

[Study](motion.md) · [Design](motion-design.md) · [25 policies and tests of evidence order](../results/motion/) · [Inspect a fast return](https://26medias.github.io/artificial-life/inspect.html?record=motion-fast-601.json)

## 14 · Can reinforcement learning produce an informative scent?

At one cell and a price of .008, shared training gave the unexposed neighbor 99.97% accuracy with a copy of the same controller. Ordered pairs of different fits averaged 46.0%. In 22 of the 56 pairs, the neighbor chose correctly less than 10% of the time.

[Study](signaling.md) · [Design and interventions](signaling-design.md) · [All 128 fits](../results/signaling/policies/) · [Per-world actions](../results/signaling/evaluation/)

## 15 · Would a costly release persist under individual selection?

At the trained price and with independent parent draws, 41.3% retained the ability to emit after 384 generations. With 10% forced same-parent placement, 96.2% did. All eight controllers started with the behavior already trained.

[Study](signal-maintenance.md) · [Design and demographic controls](signal-maintenance-design.md) · [Population histories](../results/maintenance/)

## 16 · Can a useful chemical cue arise from random synapses?

After 3,000 generations of selection on individual energy, unexposed neighbors chose the beneficial material in 82.0% of encounters with siblings and 75.2% with independently sampled parents. Between populations the corresponding scores were 49.9% and 50.4%. When individuals raised in chemical isolation first gained access to each other's traces, neighbors achieved 63.0%. The exposed individuals themselves became less successful on average when this link opened.

[Study](origin.md) · [Design](origin-design.md) · [Rebuild individuals](../examples/inheritance.py) · [Genomes](../results/origin/policies/) · [Choices and releases](../results/origin/evaluation/)

## 17 · Can the environment hold a private memory?

In 48 populations raised in isolation, substituting the final scent from a life with the opposite outcome reduced successful intake from .846 to .731. Replacing the full history of scent readings gave .404. In some populations, changing the last reading had almost no effect even when the earlier ones mattered a great deal.

In 512 new populations, previous access to one's own scent increased the neighbor's success by 15.63 percentage points when a link first opened. No individual in that contrast had sensed a neighbor during evolution.

[Pathway comparison](field-memory.md#does-a-private-trace-become-useful-to-a-neighbor) · [Private memory tests](field-memory.md) · [Intervention and factorial design](field-memory-design.md) · [Per-trial data](../results/field-memory/)

## 18 · Does individual survival favor coordination?

When each individual's time alive determined its chance to reproduce, intact litters evolved more coordinated travel under direct pursuit and closer spacing under interference. In the latter case seeing peers gained a focal individual 7.40 ticks if its companions could also see them and cost 2.90 if its companions could not.

[Study and collision follow-up](dispersal.md) · [Design](dispersal-design.md) · [320 populations](../results/dispersal/policies/) · [Individual sensory interventions](../results/dispersal/focal/)

## 19 · Which deposits can carry a memory?

In 128 populations, exchanging deposits older than a tick with a twin that had the opposite experience reduced successful intake by 21.45 percentage points. The most recent deposit and neural state were unchanged at the exchange. Afterwards every individual could sense, act and emit again.

[Study](persistence.md) · [Design](persistence-design.md) · [Population results](../results/persistence/fresh/)

## 20 · Can an internal signal anticipate an injury?

Training one concentration to predict benefit and one to predict injury improved direct prediction in all eight paired runs. It made little difference to return. Exchanging the two concentrations between individuals reversed their response to an unfamiliar surface after a single contact.

[Study](appraisal.md) · [Design and engineering pilot](appraisal-design.md) · [40 fitted controllers](../results/appraisal/policies/) · [Paired lives](../results/appraisal/evaluation/)

## 21 · Can the same intake policy survive in a mobile body?

Without any movement training, a controller adapted to a walking body by repeatedly returning to familiar materials. Blocking a return movement cost 12.2 ticks of life relative to blocking a different option. The effect increased when resources replenished immediately.

[Study](foraging.md) · [Transfer design](foraging-design.md) · [Four bodies and movement interventions](../results/foraging/)

## 22 · Can a partner carry an experience back to its source?

In populations of siblings that evolved with two-way transmission, replacing the exposed individual's outgoing scent reduced its own success from .855 to .316. With the return path closed, this substitution had no effect on the original individual's actions. Neither individual could sense its own scent.

[Study](return.md) · [Directed transmission and selection design](return-design.md) · [All 256 new populations](../results/return-path/fresh/)

## 23 · Can a private store compensate for constant internal signals?

When the internal concentrations stayed fixed, 92.3% of unrelated marks were similar enough to overwrite a previous association. Changing the memory encoder alone reduced this to 0.77%. Broad matching helped in correlated streams and cost 28.8 ticks of life in a persistent landscape.

[Study](addressing.md) · [Memory address exchange design](addressing-design.md) · [All transfers](../results/addressing/)

## 24 · Can selection change what an organism treats as familiar?

Selection changed how sensory measurements were used to retrieve memories. In fresh lives with empty memories, individuals from stable populations lived 9.55 ticks longer in a stable world. Those from fast-changing populations lived 2.28 ticks longer under rapid replacement, close to the founder baseline.

[Study](recognition.md) · [Heritable recognition and competition design](recognition-design.md) · [8,960 populations](../results/recognition/) · [Transfer tests](../results/recognition/gardens/)

## 25 · Does withdrawing after injury keep an organism alive?

Accurate injury feedback prompted withdrawal in all ten fits. Against a pursuer that could change direction, the feedback prolonged life at one speed and shortened it at another. Replaying the same early movements showed that the first report also affected subsequent decisions.

[Study](pursuer.md) · [Design](pursuer-design.md) · [Recorded worlds and playback](../results/pursuer/) · [Watch one pursuit](https://26medias.github.io/artificial-life/inspect.html?record=pursuit-fast-521.json)

## 26 · Can an individual learn how to use its own body?

Each body started with zero movement weights and an unknown motor mounting. After an unexpected reversal, 12 of 1,024 full-retention learners ended with positive net energy. With 1% decay per step, 1,017 did. Erasing the actor at the reversal helped. Erasing the critic alone did little.

[Study and a failure in the energy ledger](motor-learning.md) · [Design](motor-learning-design.md) · [Private weights, transfers and corrected tests](../results/motor/)

## 27 · Can selection tune how long a learned movement lasts?

After 4,608 ticks, populations with stable motors retained 99.694% of their action and value weights per update. With a 1/128 chance of reversal each tick, they retained 99.185%. In direct competition the stable lineage stayed ahead under both hazards. Giving parents a reading of their reproductive expenditure raised persistence in changing worlds from 182 to 216 of 256.

[Study](learning-ecology.md) · [Design](learning-ecology-design.md) · [3,072 source populations and fresh competitions](../results/learning-ecology/)

## 28 · Can an internal signal regulate when a body should forget?

Two internal concentrations controlled how much of the private movement policy survived each update. Their learned timing improved net energy by 58.7% over the best constant in a mixture of stable and reversed motors. A direct recurrent readout did slightly better. Delaying the same retention values impaired recovery.

[Study](consolidation.md) · [Design](consolidation-design.md) · [24 regulators and paired replays](../results/consolidation/) · [Inspect one reversal](https://26medias.github.io/artificial-life/inspect.html?record=motor-regulated.json)

## 29 · Does a useful neural regulator spread through a population?

An inherited switch let a trained neural regulator control retention. In changing worlds, 1,011 of 1,024 fully regulated populations survived compared with 913 at fixed .99 retention. The regulated lineage also gained ground in mixed populations against both .99 and .997. The network was supplied before selection began.

[Study](gate-selection.md) · [Design](gate-selection-design.md) · [All 32,768 population runs](../results/gate-selection/)

## 30 · Can individuals learn when to take energy from one another?

After 1,024 private learning steps, the mean probability of trying to take energy in a controlled scene was 51.8% at contact and 16.2% with nobody in view. Keeping the learned pump timing beat delaying those same actions in 203 of 256 fresh worlds. Average motion was away from a nearby surface, yet many of the most frequent pump users moved toward it.

[Study and individual differences](exchange.md) · [Design](exchange-design.md) · [Private policies, costs and interventions](../results/exchange/)

## 31 · Do acquired differences survive a change of neighbors?

Movement and pump weights learned together produced more net energy than mismatched weights in 216 of 256 source groups. After 512 further decisions with unfamiliar partners, withdrawal frequencies still correlated across two contexts at .665. When the focal weights were erased, the correlation was −.011.

[Study](individuality.md) · [Design](individuality-design.md) · [Replication and all 18,432 pairings](../results/individuality/)

## 32 · Does access to a learned transfer mechanism spread?

Cheap pumps gave carriers a competitive advantage when they could learn both movement and pump use. With uniform pump choices, carriers lost ground at every price. Even at the lowest price, a pure population of carriers ended smaller than one without pumps.

[Study](pump-access.md) · [Design and pilot](pump-access-design.md) · [Rare founders and population records](../results/pump-access/)

## 33 · Can a single early exchange change a later habit?

A single successful withdrawal increased the probability of trying again in a matched scene by 8.9 percentage points after 1,024 further decisions. Changing only the perceived outcome reproduced most of the effect. The final window showed little difference in net energy. A loss during idleness changed both movement and pump choice, with no clear lasting avoidance.

[Study](first-exchange.md) · [Design](first-exchange-design.md) · [All four continuations](../results/first-exchange/)

## 34 · Which action should receive credit for an experience?

When a body could reinforce one of two policies per tick, learned timing yielded 27.5% more early net energy than the best fixed lottery. Shifting the same updates in time reduced early gain by 34.0%. Always reinforcing both policies matched the early mean when that limit was lifted. A fixed split did better over a longer life.

[Study](credit.md) · [Design and pilots](credit-design.md) · [24 regulators and all evaluations](../results/credit/)

## 35 · Does the regulator use its recent sensory history?

A replacement frame still changed the proposed chance of reinforcing the pump by 1.85 percentage points three decisions later. Restoring the previous concentrations removed the effect. A small imitation of the regulator lost 13.3% of early net energy. A designed rule using touch and recent pump use sometimes matched the trained network.

[Study](credit-memory.md) · [Design](credit-memory-design.md) · [Paired results](../results/credit-memory/) · [Reusable replay tool](../alife/analysis/impulses.py)

## 36 · Can a body use what it learned about a particular neighbor?

A navigator approached markings that had accompanied an energy gain and withdrew from others after a loss. Around neighbors with fixed pump directions, swapping markings across those directions dropped survival from 82.1% to 28.8% compared with a swap within each direction. Around neighbors learning their own strategies, a swap had little effect on survival.

[Study](markings.md) · [Design](markings-design.md) · [Contact histories and paired continuations](../results/markings/)

## 37 · Can one population's experience shape another's appearance?

When contact raised reproductive weight, some populations evolved markings that resembled a surface a navigator had learned to approach. Selected descendants made contact in 30.42% of new encounters and neutral descendants in .25%. Swapping the beneficial marking almost eliminated the advantage. Just 54 of 160 populations accounted for 99.8% of contacts.

[Study](resemblance.md) · [Design](resemblance-design.md) · [Selection records and fresh lives](../results/resemblance/)

## 38 · Why did only some populations evolve a lookalike?

When offspring copied their parents' markings exactly, the same 16 populations out of 160 achieved frequent contact after 128 and 512 generations. With the original mutation size, 54 rose to 88. With a larger mutation, 101 rose to 151. Removing the first reproductive advantage mattered more for ancestry than for later behavior.

[Study](discovery.md) · [Design](discovery-design.md) · [Ancestry and contact records](../results/discovery/)

## 39 · Does resemblance help in a crowd with no fixed order of contact?

A neighbor with a selected marking took 34.5% more energy from the navigator in free movement. When all four withdrawing neighbors wore markings from the same population, the extra payment to the first one fell by 75%. Receiving less energy from the other bodies cost the navigator more than the increase in withdrawals.

[Study](crowd.md) · [Design](crowd-design.md) · [World records](../results/crowd/)

## 40 · Can an individual learn a preference before its first meal?

Before ever sampling a material, an observer used changes in supply left by another body. Its probability of choosing a helpful material rose from 49.99% to 99.72%. A simple programmed rule reached 99.94%. When the two bodies had opposite needs, the new memory slowed recovery from injury.

[Study](observation.md) · [Design and follow-up](observation-design.md) · [Trained policies and paired observations](../results/observation/) · [Run a comparison](../examples/observation.py)

## 41 · Can a preference pass through 16 individuals without further feedback?

Only the first body received feedback. After 16 transfers, the final observer gave materials that helped the founder a 98.98% chance of being chosen. With one transfer blocked this fell to 50%. The last two bodies still agreed on the exact material at handover 99.70% of the time.

[Study](chains.md) · [Design](chains-design.md) · [Measurements](../results/chains/)

## 42 · Do groups travel together when both sides have to see to steer?

Peer vision added 6.8 ticks of life against a pursuer with short reach. Heading agreement averaged .980 in the absence of a pursuer. Close spacing, agreement and sustained travel coincided on just four of 196,608 measured ticks. One controller selected with random ranks met all three on 99.5% of ticks.

[Study](hunt.md) · [Design](hunt-design.md) · [Measurements](../results/hunt/) · [Inspect a pursuit](https://26medias.github.io/artificial-life/inspect.html?record=optics-short.json)

## 43 · Can using the ground change which collective movement survives?

With ground sensing and vision, groups stayed close on 99.75% of ticks. They met the full test for traveling together on just 5 of 196,608. Making each body rely on its own openings in the surface cut intake on the recorded paths by 42%.

[Study](grazing.md) · [Design](grazing-design.md) · [Measurements](../results/grazing/) · [Compare two surfaces](https://26medias.github.io/artificial-life/inspect.html?record=grazing-transfer.json)

## 44 · Can a successful group leave a lasting population?

Starting with two inherited controller types added 135 occupied ticks over the average of the single-type starts. At tick 2,304 only 146 of 896 mixed worlds still held any bodies. Every surviving world had lost one of the two types.

[Study](succession.md) · [Design](succession-design.md) · [Measurements](../results/succession/) · [Inspect a mixed population](https://26medias.github.io/artificial-life/inspect.html?record=succession-mixed.json)

## 45 · Can a body learn what predicts injury in its own lifetime?

Two individuals saw the same six contacts in different orders. With four learned comparisons weighted by private prediction scores, the probability assigned to the correct outcome reached 95.5% under an appearance rule and 98.7% under speed. The same confidence increased errors after a sudden reversal.

[Study](evidence.md) · [Design](evidence-design.md) · [Forecasts](../results/evidence/evaluation/) · [Example](../examples/evidence.py)

## 46 · Do different forecasts of injury change how a body moves?

Swapping only four private prediction scores between individuals reversed their choices when speed and appearance disagreed. In stable worlds, adaptive scores increased average net gain by .415 compared with fixed weights. The advantage disappeared with drift and reversed when effects suddenly changed.

[Study](anticipation.md) · [Design](anticipation-design.md) · [Measurements](../results/anticipation/) · [Inspect a score exchange](https://26medias.github.io/artificial-life/inspect.html?record=anticipation-swap.json)

## 47 · When should a body forget what it learned?

After the first unexpected reversal, a trained regulator kept 5% of the previous contact weights. It normally kept 77%. Replaying the retention rates from a stable world showed that changing the influence of old contacts helped more than changing how much the body trusted each sensory comparison.

[Study](revision.md) · [Design](revision-design.md) · [Fitted regulators and measurements](../results/revision/) · [Run two lives](../examples/revision.py)

## 48 · Can changing how long a memory lasts help a moving body recover?

Reducing the influence of old evidence after new contacts cut injuries from 3.76 to 2.19 over 192 ticks after a change. It cost a little return when the environment stayed the same. A simple pair of fixed rates gave the largest average return after a change.

[Study](relearning.md) · [Design](relearning-design.md) · [Measurements](../results/relearning/)

## 49 · Does an organism gather the evidence its memory needs?

A gradual memory update led to more informative encounters. An immediate updater made better predictions given the same evidence. Both effects appeared in all seven follow-up fits, and they nearly canceled when each moving body relied on its own history.

[Study](sampling.md) · [Design](sampling-design.md) · [Measurements](../results/sampling/)

## 50 · Can the timing of change select for forgetting?

Newborns inherited how much to keep from earlier contacts. The population mean rose from .50 to .596 in stable worlds and fell to .436 where outcomes reversed every 128 ticks. A control population inherited the same traits but expressed constant rates.

[Study](seasons.md) · [Design](seasons-design.md) · [Measurements](../results/seasons/)

## 51 · Can a body foresee contact from images alone?

Four panoramic images cut contact prediction loss by 37% compared with a single image. When the last panorama was identical, the history model ranked a direct approach above a retreat in 94% of pairs. Doubling the surface’s size, distance and speed made it possible to change the outcome without changing a single pixel.

[Study](looming.md) · [Design](looming-design.md) · [Measurements](../results/looming/) · [Test the two eyes](https://26medias.github.io/artificial-life/vision.html)

## 52 · Can an organism learn when and where to take a second look?

Two surfaces can look identical until the eye moves. A controller trained with close calls chose a view that ranked the coming contact higher on 96% of clear pairs. Random movement reached 70%. In ordinary scenes, the controller trained on those scenes alone made better predictions and moved less.

[Study](aperture.md) · [Design](aperture-design.md) · [Measurements](../results/aperture/) · [Choose a view](https://26medias.github.io/artificial-life/aperture.html)

## 53 · Can a body learn to escape an approach using images and a single past injury?

After a single injury, a body with a four-image eye avoided 85.9% of direct repeat contacts. One image at a time gave 24.0% despite working memory. Muting two private forms of association erased avoidance. A sudden fast return hit even the four-image body 75.5% of the time.

[Study](escape.md) · [Design](escape-design.md) · [Measurements](../results/escape/) · [Replay](https://26medias.github.io/artificial-life/inspect.html?record=escape-preview.json)

## 54 · Can visual experience during an approach give a lineage an advantage?

With four founders of each type, the four-image lineage accounted for 57.3% of the time lived over 1,000 ticks. It lost in the pilot pair and won in seven follow-ups. Making movement cheaper increased its lead.

[Study](competition.md) · [Design](competition-design.md) · [Measurements](../results/competition/)

## 55 · Can a familiar danger change a later decision without touching the body?

After a familiar surface disappeared and its image cleared, an earlier approach could still affect a choice about a different material. Some actors moved more readily and some moved less. Replacing hormone signals alone had a much smaller average effect.

[Study](aftereffect.md) · [Design](aftereffect-design.md) · [Measurements](../results/aftereffect/)

## 56 · Does seeing other bodies during learning help a lineage compete?

An actor given additional training in a population took 58.7% of time lived against its earlier version. In 21 new comparisons between actors trained with visible and dark peers, changing the test from dark to visible peers shifted the outcome toward the visible-trained lineage every time.

[Study](residents.md) · [Design](residents-design.md) · [Measurements](../results/residents/) · [Repeated training and both test conditions](specialization.md) · [Follow-up design](specialization-design.md) · [Follow-up measurements](../results/specialization/)

## 57 · Can a learned dodge turn a near miss into an injury?

Two selected actors dodged every direct return yet steered into near misses on opposite sides. The other six avoided all 6,144 passes at the test distance. Reversing the earlier images caused injuries on 4.5% of their passes.

[Study](passing.md) · [Design](passing-design.md) · [Measurements](../results/passing/) · [Replay](https://26medias.github.io/artificial-life/inspect.html?record=passing-161037.json)

## 58 · Can smell retrieve a memory formed through sight?

A body stored the effects of two contacts through sight. It recalled the right outcome through smell 72.8% of the time. Changing the alignment between the senses brought recall back to chance while leaving every same-sense score unchanged.

[Study](coincidence.md) · [Design](coincidence-design.md) · [Measurements](../results/coincidence/)

## 59 · Can a body trained to move by sight use smell in the dark?

A controller trained to move in light used memory to avoid .307 injuries per life after dark. The extra movement paid off when the materials kept their effects. When effects reversed, the cost of carrying the memory across senses was over five times the original benefit.

[Study](nocturnal.md) · [Design](nocturnal-design.md) · [Measurements](../results/nocturnal/) · [Replay](https://26medias.github.io/artificial-life/inspect.html?record=nocturnal-dusk.json)

## 60 · Can an individual learn the link between its own senses?

Each body started with 54 zero synapses and a different order of smell channels. Recall of visual experiences through smell reached 67.5% after 64 simultaneous scenes. Swapping when the smells arrived gave 50.4%. After a change in wiring, bodies could learn again.

[Study](rewiring.md) · [Design](calibration-design.md) · [Measurements](../results/rewiring/)

## 61 · Can a moving body learn the link between its own senses?

Each moving body learned a link between its own senses over 48 ticks. Keeping it added .105 net units after dark. Learning five times as quickly made every follow-up motor perform worse than removing the link.

[Study](twilight.md) · [Design](twilight-design.md) · [Exchange materials and paths](donors.md) · [Measurements](../results/twilight/) · [Run the example](../examples/branch_senses.py)

## 62 · Do residents travel together when they can see each other?

Traveling trios appeared in 2.7% of worlds with visible bodies and 30.5% with transparent bodies. Even bodies in separate worlds could appear to flock when the same materials drifted past. Regrouping their paths across unrelated environments brought alignment back to chance.

[Study](neighbors.md) · [Design](neighbors-design.md) · [Independent-world control](overlays-design.md) · [Measurements](../results/neighbors/) · [Inspect a trio](https://26medias.github.io/artificial-life/inspect.html?record=overlays.json)

## 63 · Does the ability to learn a link between senses help a lineage persist?

After one day, individuals recalled whether a material helped or hurt with 79% accuracy for materials they had touched and 37% for others. Over eight nights, lineages that could form a link between sight and smell took 46.5% of time lived against those without the link.

[Study](daylight.md) · [Design](daylight-design.md) · [Test the map and the contact records separately](daylight-probe-design.md) · [Change the movement price after dark](night-cost.md) · [Measurements](../results/daylight/)

## 64 · Can a body learn when to use an acquired sensory link?

A trained gate gave a sight–smell link 60% weight during aimed approaches and 14% in a crowd. It beat every fixed mixture tested across those two settings combined. Four internal concentrations preserved a memory of a crowd. A direct gate performed about as well. Neither handled a reversal of material effects.

[Study](arbitration.md) · [Training and tests](arbitration-design.md) · [Competition](inherited-arbitration-design.md) · [Memory](arbitration-memory-design.md) · [Measurements](../results/arbitration/) · [Replay](https://26medias.github.io/artificial-life/inspect.html?record=arbitration-injury.json)

## 65 · Can two survival pressures favor sustained travel together?

Flocking appeared on 53.65% of measured steps after group selection under both hunger and pursuit. Either risk alone gave less than .01%. Scrambling the motion seen on peers abolished close travel. A different controller selected with peer images masked lived about as long.

[Study](pressures.md) · [Design](pressures-design.md) · [Apparent turn design](apparent-turn-design.md) · [Measurements](../results/pressures/) · [Replay](https://26medias.github.io/artificial-life/inspect.html?record=surface-peers.json)

## 66 · Will selection for feeding favor moving a loose object?

A controller selected for intake pushed a rough disk and fed on the trail. Scraping supplied 10.14 of 13.02 food units. Some untrained networks already pushed effectively. After selection, fresh networks from the same searches did so much more consistently.

[Study](abrasion.md) · [Design](abrasion-design.md) · [First generation comparison](first-draw-design.md) · [Measurements](../results/abrasion/) · [Watch a push](https://26medias.github.io/artificial-life/inspect.html?record=surface-disk.json)

## 67 · Can a learner change how it uses an inherited motor skill?

A body chose between two fixed steering networks using its own intake. When scraping began to expose food the mean preference shifted toward pushing after two feeding intervals. When scraping stopped, the reverse took 34. Learning gained 36.7 food units over random choice and lost 6.1 to the better constant.

[Study](bouts.md) · [Design](bouts-design.md) · [Measurements](../results/bouts/) · [Run a branch](../FRAMEWORK.md#learn-when-to-use-an-inherited-motor)

## 68 · Can a rule for choosing how to feed transfer to a different kind of body?

A rule for choosing filters transferred to a body with two steering networks. The direct network earned 142.9 food units against 139.0 with the better fixed motor. The network with accumulating signals averaged 111.8. In a follow-up, half the bodies never tried a newly useful motor in twelve opportunities.

[Study](transfer-choice.md) · [Transfer design](transfer-choice-design.md) · [Trial design](trial-choice-design.md) · [Measurements](../results/transfer-choice/) · [Replay](https://26medias.github.io/artificial-life/inspect.html?record=choice-report.json)

## 69 · Can a body detect the need to try another action before it tries one?

When scraping stopped exposing food, the chance of trying a different motor within twelve decisions rose from 0.25% to nearly 100%. When scraping started, it went from 42.74% to 43.00%. A simpler selector already gave a trial 75% probability before receiving any new evidence.

[Study](departure.md) · [Design](departure-design.md) · [Measurements](../results/departure/) · [Compute a first switch](../FRAMEWORK.md#predict-the-first-departure-from-a-routine)

## 70 · Does an inherited way of traveling spread when other bodies can compete?

Families with ordinary vision took 56.85% of time lived when seven of 14 founders could see peers. One such founder among thirteen adapted rivals lost share on average. Lethal capture reduced the advantage of ordinary vision.

[Study](mixed-travel.md) · [Design](mixed-travel-design.md) · [Measurements](../results/mixed-travel/) · [Replay](https://26medias.github.io/artificial-life/inspect.html?record=mixed-travel.json)

## 71 · Can individual selection favor trying a costly alternative?

In lineages where a poor filter could improve without warning, 92.30% tried it within twelve decisions. With fixed yields the figure was 28.79%. Unselected founders tried it even more often but barely changed their next choice after a rich meal.

[Study](prospecting.md) · [Design](prospecting-design.md) · [Newborns and measurements](../results/prospecting/) · [Inherit a choice circuit](../FRAMEWORK.md#give-each-body-its-own-rule-for-choosing-a-motor)

## 72 · Does a family gain more from seeing peers when other families can see them too?

A family gained 338 decisions across its members from seeing its peers when the other families could see too. When the others had peer vision blocked, the gain fell to 55 decisions. The whole population lived longer with mutual visibility.

[Study](companions.md) · [Design](companions-design.md) · [Measurements](../results/companions/)

## 73 · Does inherited sampling help in a new body?

A decision rule inherited from stationary bodies helped a moving body use a new food source. Descendants of populations that experienced hidden improvements gained 19.36 food units over descendants from stable environments. Doubling the internal reading of each meal erased that advantage.

[Study](mobile-trials.md) · [Design](mobile-trials-design.md) · [Measurements](../results/mobile-trials/) · [Newborn circuits](../results/prospecting/cohorts/)

## 74 · Can a population evolve a way of moving through its own births and deaths?

Over 8,192 decisions, 479 of 896 populations with inherited, mutable steering survived. On fresh ground their descendants traveled together less often and lived longer than random families of the same sizes in all seven follow-up comparisons. Comparing them with the original 14 unrelated founders instead reversed the sign of the travel difference.

[Study](turnover.md) · [Design](turnover-design.md) · [Measurements](../results/turnover/)

## 75 · Do bodies follow others onto ground that is easier to eat from?

With a lethal hunter, 40.3% of food depended on ground opened earlier by others. Accurate peer motion added 9.9 steps of life on shared ground and 7.0 when access to earlier work was restricted. Accurate motion did not raise the observed rate of arriving alone on recent tracks.

[Study](openings.md) · [Design](openings-design.md) · [Measurements](../results/openings/)

## 76 · Can a body calibrate its own sense of intake?

A moving body gained 19.42 food units from comparing meals with a private running average when its sensor changed scale. It lost 10.89 units at the original scale. The same tradeoff appeared in a stationary body with the same inherited choice rule.

[Study](relative-intake.md) · [Design](relative-intake-design.md) · [Measurements](../results/relative-intake/) · [Use the receptor](../FRAMEWORK.md#adapt-a-private-feedback-scale)

## 77 · Which private memory carries a learned escape?

After one injury, bodies with a four-image eye escaped 89.0% of familiar returns. Moving only the injury record into a twin that experienced a gain produced 88.5% escape. Moving every other private state together produced none. The association lasted through 96 empty ticks.

[Study](recall.md) · [Design](recall-design.md) · [Measurements](../results/recall/) · [Exchange the record](https://26medias.github.io/artificial-life/inspect.html?record=recall.json)

## 78 · Can a hungry body learn to risk a familiar injury?

A regulator with access to internal reserves gained 3.15 steps of life in a 48-step current. Updating its signals without passive retention gave the longest survival. Fixing its readings at half capacity cost 12.70 steps.

[Study](hunger.md) · [Design](hunger-design.md) · [Measurements](../results/hunger/) · [Body and receptor](../FRAMEWORK.md#sense-two-competing-needs)

## 79 · Does a body need a history of hunger to risk an injury?

With a complete history of hunger, five of seven controllers usually risked a familiar injury when waiting meant death. The other two almost always refused. The same split appeared in free behavior, even though total survival was similar.

[Study](need.md) · [Design](need-design.md) · [Measurements](../results/need/) · [Survival accounting](../FRAMEWORK.md#bound-the-time-lost-to-decisions)

## 80 · Will regulation learned in a current help a moving body?

A controller trained to open two inlets gained 11.69 steps from sensing its reserves when it moved through a four-tip body. Recalling past meals helped it while moving, but cost 5.84 steps when anchored on slowly replenishing ground.

[Study](roaming.md) · [Design](roaming-design.md) · [Measurements](../results/roaming/) · [Replay](https://26medias.github.io/artificial-life/inspect.html?record=roaming.json)

## 81 · When can a useful memory lead to starvation?

When a single cell could no longer support the body, recall kept it feeding at the same spot. With 25% replenishment, 36.83% of anchored bodies starved after a run of harmless meals there. Moving the food eliminated those deaths.

[Study](depletion.md) · [Design](depletion-design.md) · [Measurements](../results/depletion/)

## 82 · Can close relatives still coordinate when their steering differs?

Among 453 surviving families, groups using copies of one descendant’s steering network traveled together on 4.61% of steps. Mixing the same descendants reduced this to 2.81%. The groups of copies also survived .93 steps longer in a separate test with a hunter.

[Study](relatives.md) · [Design](relatives-design.md) · [Measurements](../results/relatives/) · [Source populations](turnover.md)

## 83 · Can a body learn whether to repeat its own actions?

Three private weights changed how often a body repeated its own commands. On slowly replenishing ground the anchored learner lived 7.34 steps longer. Moving the body with each command reversed the effect. Learning cost 4.07 steps.

[Study](motor-history.md) · [Design](motor-history-design.md) · [Measurements](../results/motor-history/)

## 84 · Can the capacity to learn arise in a reproducing population?

All founders had a zero learning rate. When descendants could inherit changes that affected their behavior, the mean rose to .618 in anchored populations. More of these populations lasted. Among moving bodies the rate rose less and fewer populations lasted.

[Study](brood.md) · [Design](brood-design.md) · [Measurements](../results/brood/)

## 85 · Does an inherited tendency to learn help a newborn on fresh ground?

Giving the same 6,918 inherited samples to solitary bodies shortened life by 6.89 steps relative to switching the motor update off. The same inherited rates beat the neutral markers by 21.76 steps.

[Study](offspring.md) · [Design](offspring-design.md) · [Measurements](../results/offspring/)

## 86 · Can learning help a parent provide for more offspring even when it shortens life?

With eleven competitors, a learner could pay for 3.94 potential offspring per life, compared with 2.71 without motor learning. Alone it also paid more, despite living 8.53 steps less. Offspring left immediately.

[Study](fecundity.md) · [Design](fecundity-design.md) · [Measurements](../results/fecundity/)

## 87 · Can selection change what an individual finds reinforcing?

Giving offspring resources depleted both of the parent's stores. In all sixteen comparisons, an inherited weight that offset the loss rose relative to the same weight when it was silent. The mean offset almost covered the cost for stationary bodies. The difference in births was uncertain.

[Study](valuation.md) · [Design](valuation-design.md) · [Measurements](../results/valuation/)

## 88 · Can an injury teach a moving body when to risk another one?

After an injury, a hungry body touched the returning material in 83.73% of tests. A vulnerable copy did so in 9.36%. Accounting for the bodies’ different responses to a harmless meal left a gap of 50.38 percentage points. Blocking steering access to the contact record reduced it to 3.32 points.

[Study](risk.md) · [Design](risk-design.md) · [Watch the split](https://26medias.github.io/artificial-life/inspect.html?record=risk.json&tick=11) · [Measurements and fitted weights](../results/risk/)

## 89 · Does the body keep acting hungry after its reserves recover?

After recovery, a previously hungry body took a familiar risky meal 14.93 percentage points more often than a previously vulnerable copy. Three steps later the gap was 1.21 points. At that delay, exchanging just four internal concentrations exchanged the choices.

[Study](after-hunger.md) · [Design](after-hunger-design.md) · [Measurements](../results/after-hunger/)

## 90 · Can a body find food when nothing aims at it?

On ground with stationary food, 31.98% of lives included a meal. Without vision, 20.37% did. Sight added 3.89 steps of life. Memory added 0.66 steps, of which 0.28 depended on a stable link between appearance and injury.

[Study](scatter.md) · [Design](scatter-design.md) · [Measurements](../results/scatter/)

## 91 · Does an inherited way of valuing an experience help a lineage compete?

A family with its inherited adjustment for the cost of producing offspring averaged 0.29 more living descendants than its rival. The interval included a loss. Removing energy feedback from the rival instead gave the original family an advantage of 8.92 bodies while anchored and 0.28 when able to move.

[Study](lineage-test.md) · [Design](lineage-test-design.md) · [Measurements](../results/lineage-test/)

## 92 · Can an inherited circuit change what an organism learns from the same outcome?

Under alternating food supply, inherited connections from a slow regulator changed the reinforcement signal for 95.31% of eligible actions. Allowing those connections to influence behavior during evolution gave no clear advantage to descendants in new contests.

[Study](revaluation.md) · [Design](revaluation-design.md) · [Measurements](../results/revaluation/)

## 93 · What changes when a solitary learner can see its competitors?

When neighbors were invisible, sharing the food shortened life by 1.66 decisions. When food was shared, seeing the other bodies shortened it by another 0.31 decisions. With private food, seeing them cost 0.55 decisions.

[Study](visible-rivals.md) · [Design](visible-rivals-design.md) · [Measurements](../results/visible-rivals/)

## 94 · Can an organism learn routes before it needs them?

On a plane with distinct textures, a body that explored with full stores could refill either one in six moves in 98.86% of tests. Looking just one move ahead gave 50.85%. The same method worked in a volume and a network. With four repeating textures, success fell to about 25% in all three. The planner was supplied. Each body learned its own routes.

[Study](routes.md) · [Design](routes-design.md) · [Inspect a decision](https://26medias.github.io/artificial-life/routes.html) · [Fitted encoders, paths and estimates](../results/routes/)

## 95 · Can the last movement distinguish places that feel alike?

With four repeating textures, remembering the last command and sensation raised success from 26.11% to 42.42% on a network. On a plane with distinct textures, the same change cut success from 98.96% to 31.25%. The detailed memory often split experience of one place among several records.

[Study](context.md) · [Design](context-design.md) · [Measurements](../results/context/)

## 96 · Can a body learn which memory to trust before it needs a route?

Choosing a memory from its sensory predictions gave 55.51% success. Always using the current sensation gave 56.85% and won on all twelve fits. For bodies with the same number of textures available, using the individual's own predictions gained only 0.07 points over assigning the same mix of choices independently.

[Study](forecast-choice.md) · [Design](forecast-choice-design.md) · [Measurements](../results/forecast-choice/)

## 97 · Can an individual learn which memory helps it stay fed?

Learning which memory to use raised the lower of two stores from 40.10% to 40.89% of capacity relative to uniform switching. The best fixed memory reached 44.51%. With distinct textures, 45.75% of bodies using only current sensations repeatedly found one nutrient and never reached the other.

[Study](sustenance.md) · [Design](sustenance-design.md) · [Remove a learned preference](../examples/branch_memory.py) · [Measurements](../results/sustenance/)

## 98 · Can a body learn when to leave a familiar route?

Giving the body control over when to try a random movement raised the lower store from 54.89% to 59.25% of capacity on a plane with distinct textures, compared with reassigning its schedule. A fixed one-in-four probability gave 60.51%. With four textures, the planner did better without the learned switches.

[Study](exploration.md) · [Design](exploration-design.md) · [Measurements](../results/exploration/)

## 99 · Can a body find its way back between grid points?

Moving off the grid, all 1,056 individuals in the disturbed plane test reached both nutrients. They had both stores above zero just 7.80% of the time late in life. Keeping the local sensory field stable raised the lower store from 2.43% to 2.76% of capacity.

[Study](wayfinding.md) · [Design](wayfinding-design.md) · [Measurements](../results/wayfinding/)

## 100 · Can a body learn to use its own movement to find its way back?

With directions from private movement records, the lower of two stores averaged 17.67% on a plane and 4.43% with those directions erased. Yet nine of eleven fitted controllers tended to move away from the endpoint of the last meal of the scarcer nutrient. Reversing the directions helped several controllers in three dimensions.

[Study](odometry.md) · [Design](odometry-design.md) · [Measurements](../results/odometry/)

## 101 · Can a body learn what to avoid by seeing another body get hurt?

An observer opened for a new material with probability 96.40% if the earlier recipient stayed intact and 2.60% if it got hurt. Training on matched lives gave a more consistent result than independent training. Moving the paths sideways reduced the gap to 7.50 percentage points.

[Run the observers](https://26medias.github.io/artificial-life/witness.html) · [Study](witness.md) · [Design](witness-design.md) · [Measurements](../results/witness/)

## 102 · When a creature eats again, does it return to the same place?

In a landscape with repeated sources, 82.79% of subsequent meals on the plane came from a different physical copy of that nutrient. Keep only the nearest source of each kind and the lower store fell from 17.28% to 4.53% in the same lives. One fit kept using the same pair of sources.

[Study](tiles.md) · [Design](tiles-design.md) · [Measurements](../results/tiles/)

## 103 · Can an observer connect events on different parts of its eye?

When the incoming material and a neighboring body never appeared at the same bearing, observers that compared nearby readings opened 48.30 percentage points more often after a harmless outcome than after an injury. Comparing each bearing only with itself gave almost no difference. Shuffling the rays reversed the effect.

[Study](neighborhood.md) · [Design](neighborhood-design.md) · [Measurements](../results/neighborhood/)

## 104 · Can the same brain learn to feed without repeating sources?

Training on one source per nutrient raised the lower store from 1.19% to 44.13% on an open plane. All eleven follow-up pairs improved, including when repeated sources were restored. On the fixed plane, erasing the learned policy’s projections onto recorded displacements reduced its lower store to .006%.

[Study](homing.md) · [Design](homing-design.md) · [Measurements](../results/homing/)

## 105 · Can a newborn respond to a danger that only its ancestors encountered?

In vulnerable newborns the gap in contact with two kinds of ancestral materials was 7.19 points larger with the expressed weights than with a silent copy from the same family. It was 4.50 points larger in fresh worlds. A single encounter during life could reverse the inherited tendency. An arbitrary grouping changed sign in the repeat.

[Study](disposition.md) · [Design](disposition-design.md) · [Control check](disposition-check.md) · [Measurements](../results/disposition/) · [Replication](../results/disposition-check/)

## 106 · Does an inherited response help a family compete on familiar ground?

Two families competed for the same food. One inherited a tendency to approach certain colors. Its rival had those connections switched off. When we reversed which foods caused injuries, the first family lost about three percentage points of its share of time alive. The result repeated in new worlds. A control with unpredictable food during evolution left the explanation open.

[Study](home-ground.md) · [Design and replication plan](home-ground-design.md) · [Contests](../results/home-ground/) · [Fresh worlds](../results/home-ground-repeat/)

## 107 · When two visitors return, which one does a creature approach?

With two visitors on opposite paths, a vulnerable creature made first contact with its previous feeder in 77.85% of returns. After the two exchanged appearances the same figure fell to 15.01%. One brain showed the opposite effect, even though it avoided every lone approach by the visitor that had hurt it.

[Study](visitors.md) · [Design](visitors-design.md) · [Measurements](../results/visitors/) · [Use in another simulation](../HOSTING.md)

## 108 · Can current need redirect a return to one of two specific places?

Changing which nutrient was low redirected returns in six of eleven brains trained on fixed supplies. The other five always continued toward the older meal. Changing the final approach revealed that all five could respond to need when the two sites lay to either side.

[Study](sites.md) · [Design](sites-design.md) · [Measurements](../results/sites/) · [Run on another agent](../PROBES.md)

## 109 · What does an explicit displacement record buy a learner?

[Experiment design](comparators-design.md)

## 110 · Can incoming motion hide a learned ability to respond to need?

[Experiment design](heading-design.md)

## 111 · Will a change of need redirect an unprompted trip?

[Experiment design](diversion-design.md)
