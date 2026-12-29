# Can Pip learn from one bite?

[**Open the pond**](https://26medias.github.io/artificial-life/vivarium.html) · [See a case where Pip gets caught twice](https://26medias.github.io/artificial-life/vivarium.html?pond=10014) · [Run this example without a browser](examples/pond.cjs)

You’re looking at a small animal in a simulated world. You can change the world. Pip controls its own movement. The question is whether something that happens to Pip now changes a decision later.

[See how the brain works](https://github.com/26medias/artificial-life#inside-pips-brain) · [Look up a term](https://26medias.github.io/artificial-life/glossary.html) · [Follow the research](https://26medias.github.io/artificial-life/?path=injury#studies)

## Watch the first 20 seconds

Let the pond run once without touching it. If you prefer reduced motion, press **Play**.

1. **Look at the green fruit.** Pip starts hungry. Watch the energy bar rise when the fruit disappears.
2. **Watch the red jaws.** The dashed line shows where the biter is aiming. Pip swims close, gets bitten and loses health. A new entry appears under **What Pip remembers**.
3. **Look at Pip when the biter returns.** Pip moves away. Did the bite make that happen? Pip has eaten again and may simply be less hungry.
4. **Choose Test the memory.** Both copies of Pip have exactly the same hunger, injury and view at the start of the second attack. Only one keeps the record of the bite. The pale trail shows Pip’s path. The red dashed line shows the biter’s path. A view stops when that copy gets bitten.
5. **Tap a different spot in either replay.** Both biters now start there. Try near a bank. Sometimes both copies get caught. Return to the original attack, or close the replay to continue the live pond.

The first pond was chosen to make the difference easy to see. After you intervene, events can take a different course. The comparison becomes available after a biter returns to a swimmer that remembers being hurt. If the first attack misses, there’s no bite to remember yet.

## What can this swimmer see?

[**Open the pond paused**](https://26medias.github.io/artificial-life/vivarium.html?still=1). Choose **Pip’s view** at the top of the water. The gold arrow points toward the fruit. Choose **Take the fruit away** and the request almost disappears. The fruit will still be there when you close the panel.

The ring around Pip has 64 marks. Two of them receive light from the fruit. Each direction measures six parts of the light. The colors and names on the drawing help you identify the source. The network receives only the measurements. Try this again when several animals have gathered around a meal. Choose a swimmer to follow first, then open that individual’s view and tap the object you want to remove.

### Can one animal hide another?

[Try hiding the biter](https://26medias.github.io/artificial-life/vivarium.html?eye=0). This is a separate copy of pond 87. We add Moss only for the stroke when the biter starts its second charge.

1. **In front**. Moss covers the jaws. Choose **Take the biter away**. Pip gets exactly the same picture either way.
2. **A little aside**. The biter now lights up three eye directions. Their combined weight in the steering network is 4%.
3. **Farther aside**. The same three readings now get 67%. Watch the arrow swing away. Take the biter away again. The request changes by 50°.

<a href="https://26medias.github.io/artificial-life/vivarium.html?eye=4">
  <picture>
    <source media="(max-width: 680px)" srcset="results/guide/narrow/sight.png">
    <img src="results/guide/sight.png" alt="Two placements of Moss. Three red lines reach Pip’s eye in each picture. The gold arrow changes direction.">
  </picture>
</a>

Attention measures the share of weight the steering network gives each direction. An action can change through several parts of the network, including the way the eye encodes adjacent directions. To test the effect of an object, remove it and ask the whole network again. The [controlled comparison](research/line-of-sight.md) tests two angles on each side of a returning predator. It measures one decision. A turn can take multiple strokes.

### Who gets bitten if we warn Moss?

[**Play two copies of that chase**](https://26medias.github.io/artificial-life/vivarium.html?chase=12). The red biter is aiming at Pip. In both ponds Pip remembers the earlier bite. We give blue Moss a copy of that memory in only one pond.

* With no warning for Moss, both escape. With the warning, **Pip gets bitten**. The slider starts when Moss arrives, after the biter has spent 12 strokes aiming. [Stop at stroke 4](https://26medias.github.io/artificial-life/vivarium.html?chase=12&move=4). Pip starts to move differently. In the pond with the warning, the bodies first touch on stroke 15 and the bite comes on stroke 18.
* Choose **Hide Moss from Pip**. Moss is still in the water and can still touch Pip. Both escape in both ponds. Seeing the neighbor mattered to that outcome.
* [**Try a new pond**](https://26medias.github.io/artificial-life/vivarium.html?chase=4&case=46135). Here we introduce Moss earlier, before the biter takes aim. The warning saves Moss. Choose **Farther aside**. Now Moss is bitten only with a warning. These two starting positions come from one of the 256 ponds we measured.

[**Watch a bite switch swimmers**](https://26medias.github.io/artificial-life/vivarium.html?chase=0&case=46002&net=B). Both animals now use brain B. With no warning, Moss is bitten. Give Moss the memory and Pip gets bitten instead. Choose **How often does a warning help?** In the same arrangement, the bite switched swimmers in 81 of 256 ponds. Only three went from a bite to both animals escaping. Choose any result to see a case that produced it. Select it again to see another.

The slider advances both scenes together. Each freezes at its own outcome. The drawings are larger than the bodies used to check contact. The warning is a change we make ourselves. Neither animal has a way to send a message. [How often does a warning help?](research/two-swimmers.md) · [Run without graphics](examples/two-swimmers.cjs)

## Inside a decision

[Open Pip’s working brain](https://26medias.github.io/artificial-life/brain.html#measurements). The biter has appeared for a second time. Pip gets twelve chances to move while the biter aims. On decision 13 the biter charges. Freeze that instant and try **Hide it**.

1. **Eye.** Three of the 64 directions pick up the biter. Each one measures the same six bands of light with or without the warning. The trained visual encoder reads four frames together.
2. **Memory.** A touch left behind a light pattern and the injury Pip sustained. The current pattern matches. Blocking this one lookup leaves the fruit memory in place.
3. **Signals.** Four internal levels change gradually. They help the brain carry information from one decision to the next. You can see each level before and after the update.
4. **Steering.** The same view leads to two requests about 150° apart. The arrow shows the weighted sum of eight compass directions and resting. The percentage measures how strong the combined push is, relative to putting all the weight on a single direction.
5. **Body.** A swimmer can turn only about 25° in a stroke. Look at the direction of Pip’s nose, then the yellow arrow. Moving takes time.

This comparison changes one decision on Pip’s original path. Both calculations begin with the same recent sights and internal state. Scrub to decision 1. The difference in aim is less than 1° there, although the strengths are quite different.

[Change the timing across the chase](https://26medias.github.io/artificial-life/brain.html). Now each decision affects the swimmer’s next view. A copy that can use the warning only while the biter aims gets bitten on move 27. Restore the warning when the biter charges instead, and this particular swimmer escapes. In [256 new ponds](research/timing.md), we hid the warning for one second at a time. Across seven other trained brains, 50.8% escaped on average when the interruption came during aiming and 34.2% when it came as the charge began. One of those brains never escaped under any of the six settings.

## How did Pip learn to swim?

[Try First swim, Halfway and Near the end](https://26medias.github.io/artificial-life/brain.html#training). First swim loads the eye after its own training but before the rest of the network has learned to move. Halfway uses the connections after 600 updates. Near the end uses the ones after 1,100. In each case the research code saved a complete working network.

<a href="https://26medias.github.io/artificial-life/brain.html#training">
  <picture>
    <source media="(max-width: 680px)" srcset="results/guide/narrow/swim.png">
    <img src="results/guide/swim.png" alt="Two stages of training produce a small shared network. Each new individual gets its own body and fresh private memories.">
  </picture>
</a>

The falling line in the first plot means the eye got better at predicting touch. The rising line in the second plot means the swimmers survived longer in training. These plots show Pip’s run. We also tested [seven other brains](research/swimming.md). The number of encounters in which a bite memory saved the animal could fall even as training survival improved.

The replay starts in a quiet pool. We hold a swimmer still, give it a view of a biter and the sensation of an injury, then let the biter come back. Two copies get to swim. Only one retains the record of the bite. A push of 1.00 away means the request points directly away at full strength. A push of zero can still send the body sideways. Notice the delay between requesting a turn and swimming along the new path.

Use **Training updates** to visit every saved version. Choose **Brain** to change the whole training run. Change the pond number to give the biter a new appearance and approach. Link to this test opens the selected brain, stage and pond. This exercise isolates a single encounter. See [the opening pond](#watch-the-first-20-seconds) to let the first experience unfold while the swimmer is free to move.

## What changes while a swimmer waits?

[Watch two copies of brain A](https://26medias.github.io/artificial-life/brain.html#signals). Both remember the bite. Choose **Wait before the bite** to give one swimmer four extra seconds of quiet before it ever sees the red jaws. The body stays still. The brain gets 48 more chances to update four private numbers.

1. Choose **Pause at the charge**. How fast is each swimmer moving? Choose **Wait after the bite**. Does it matter which side of the injury the wait comes on?
2. Choose **Restore signal 4**. This time both swimmers wait. Just before the return, give the second swimmer one number from its quicker start.
3. Move back to the first stroke. Below the chase, read how much of signal 4 survived from the previous stroke and how much the brain added. Move ahead to see what happens after we stop intervening. While paused, use **Link to this move** to share [the instant the biter charges](https://26medias.github.io/artificial-life/brain.html?restore=4&move=13#signals).
4. [Try Pip](https://26medias.github.io/artificial-life/brain.html?network=197011#signals). The same four seconds change the speed. Can both swimmers still get away?

<a href="https://26medias.github.io/artificial-life/brain.html?restore=4#signals">
  <picture>
    <source media="(max-width: 680px)" srcset="results/guide/narrow/endocrine.png">
    <img src="results/guide/endocrine.png" alt="Three recent snapshots of the senses and body feed a neural regulator. The fourth of four signals can alter how fast the swimmer is moving when the predator charges.">
  </picture>
</a>

The [study](research/second-chances.md) started with a puzzle. One brain escaped every time in a short test and never in the living pond. The [Node example](examples/second-chances.cjs) lets you exchange all four signals between those two lives.

## Things you can change

| Try this | Watch for |
| --- | --- |
| Choose **Drop food**, then tap open water. | Which swimmer turns toward the fruit? A nearby swimmer can eat it first. |
| Choose **Send a biter**, then tap the water. | The predator aims for one second, then charges straight. A swimmer can move out of its path or get trapped near a bank. |
| Choose **Be a firefly**. Drag your light to touch a swimmer. Then place it again. | **Give food** feeds the swimmer. **Sting once** takes 36 points off its health. The red warning is for you. The swimmer sees the same light each time. |
| Choose **Try both** under the firefly. | In two quiet ponds, you fed one swimmer and stung the other. See who comes back. Your own pond stays paused. |
| Choose **Add a friend**, then tap the water. | The new swimmer has never experienced food, fireflies or bites. Compare it with the first swimmer. |
| Tap a swimmer or choose **Life story**. | The portrait, energy, health and memories belong to that individual. Parents pay energy to have a baby. Children can swim and turn a little differently. |

The sliders button opens **Pond settings**. Stop automatic arrivals to set up an encounter yourself. Turn off memory to block access to all contact records while still allowing new ones to form. The comparison above is more specific. It removes only one record.

You can focus the pond with Tab, use the arrow keys to move a pointer, and press Enter to place something. In **Test the memory**, arrow keys over a replay move the starting biter. In the family comparison, they take you one stroke at a time. **Save** downloads the pond number and your actions. **Load** repeats them and pauses. The file stays on your device. Use the [population lab](VIVARIUM.md) for saves from the earlier vivarium.

## Watch a family grow

[**Meet Dew at birth →**](https://26medias.github.io/artificial-life/vivarium.html?family=Dew) This starts the ordinary pond and runs it to 1:44. Pip’s first child, Moss, has just had a baby. The names identify three generations in this pond.

1. **Read across the birth record.** Moss can turn 97.3% as far as Pip in one stroke. Dew can turn 95.2% as far. The small changes come from the reproduction rule. Both animals have the same trained connections, and each has a separate memory.
2. **Choose Try a warning.** In both ponds the biter is charging toward Moss. We copy one memory from Moss into the purple baby in just one pond. That changes which way Dew turns. Without the warning, Dew is bitten at the age of 1.5 seconds. Press **Play** if the replay starts paused.
3. **Choose Back to family, then Follow Dew and Play.** The comparison left your live pond at birth. Look for the first bite under **What Dew remembers**. Reopen **Life story**. The record still shows no bite memory at birth, and the first bite now appears below it.
4. **Select Moss in the family tree.** You can try the same question at Moss’s own birth. This time the biter arrives much later. Choose **From birth** to watch what happened before the attack.

[Watch a parent get bitten instead](https://26medias.github.io/artificial-life/vivarium.html?family=Moss&pond=47091) · [See a warning backfire](https://26medias.github.io/artificial-life/vivarium.html?family=Moss&pond=47115&net=F) · [How often it helped](research/firstborn.md)

**In your own pond**, the tree remembers every birth and death. Adding a friend starts a separate family. The last eight births with a warning available can be tested if memory was on and an attack was underway or scheduled. Both copies start at birth and run without any further player actions. The red ring marks the animal bitten. A close view uses the same framing on both sides.

**Save** stores the brain number, pond number, time and your actions. **Load** reconstructs the family from them. In [the headless example](examples/pond-family.cjs), run `node examples/pond-family.cjs` for Dew, or `node examples/pond-family.cjs 47115 F 2` to replay the firstborn in pond 47115 with brain F.

## Would Pip follow you?

[Start with two copies of Pip](https://26medias.github.io/artificial-life/vivarium.html?firefly=Pip). You’re the light. Both swimmers have 65% energy, 65% health and the same view. They remember your last visit differently.

1. Watch who turns away. Lower **Energy** to **22%**. This time both reach you, but the swimmer you stung takes seven extra strokes.
2. Choose **New color**. Could either swimmer recognize you in disguise? Try **Hide memories** to keep your appearance and block both swimmers’ access to their contact records.
3. Switch back to **Same light**. Compare [brain A](https://26medias.github.io/artificial-life/vivarium.html?firefly=A&energy=22) and [brain B](https://26medias.github.io/artificial-life/vivarium.html?firefly=B&energy=22). They trained separately on the same problem. Move the light in either pond to change the approach for both swimmers.

The two copies in this test had a controlled first encounter. We held each still, gave it the sensation of a meal or an injury and let seven decisions pass without the light. Their internal signals can differ. The light returns for four seconds and the comparison stops at first contact or time runs out. These are fresh simulations, separate from the swimmer in your pond.

In [1,792 paired returns with seven other brains](research/firefly.md), the previously stung swimmer reached the familiar light 939 times at 22% energy and never at 65%. Even the ones that returned took longer than their fed counterparts. Reaching a player can mean several things. A hungry animal also approached a completely unfamiliar light.

## What did we put in the animal?

| Part | Who supplied it? |
| --- | --- |
| Eyes | We gave each animal 64 directions of vision. Nearby surfaces can hide distant ones. A surface reflects six bands of light. Each new pond assigns different patterns to the same things. The creature never receives the words “fruit,” “biter,” “player” or a target position. |
| Steering | The [network](research/risk.md) learned in other simulations through reinforcement learning. Its weights stay fixed in the pond. It combines the current image, the last three images, remembered contacts and slowly changing internal signals to choose movement. |
| Memory | We wrote the mechanism that stores a touch and its effect. Each swimmer fills its own eight places in memory. A similar touch can replace an earlier one. Twice touching something without food or injury reduces that pattern’s visibility. This rule helps swimmers stop pressing against each other. |
| Body | We wrote the turning limit, gradual acceleration, short pause while eating, energy costs, growth, healing and death. The body blends the network’s nine movement outputs into one steering force. No rule points it at fruit or away from biters. |
| Offspring | An adult can transfer energy to a baby after 36 seconds. Babies inherit speed and turning traits with small changes. They have fresh memories. You can watch families change here. That alone cannot tell you that natural selection improved a trait. |
| Pond | We chose the opening positions, fruit schedule, attack timing and how a biter aims. Illumination, names, labels and expressions are for the viewer. The plants around the edges are scenery. |

## Does it repeat?

We ran **256 additional ponds** with the same trained brain and no player interventions. Each began with fruit in the same place. All 256 swimmers reached it before the first attack. The average trip took 3.25 seconds. The first attack caught every swimmer. We then repeated the return from the same starting state in each pond.

| On the second attack | Number of ponds |
| --- | ---: |
| Only the swimmer with the bite memory escaped | 227 |
| Both got bitten | 29 |
| Only the swimmer without that memory escaped | 0 |
| Both escaped | 0 |

This is evidence that one stored experience changed behavior in a particular setup. It doesn’t show that a swimmer experiences fear or that any trained brain would behave this way. The biter starts in the same position in the two copies. Because it aims at a moving swimmer for one second, its final direction can differ. The [two-visitor study](research/visitors.md) tests more brains under different conditions.

### Repeat the check

With Node 24, run these commands from the repository or the [downloadable kit](https://26medias.github.io/artificial-life/creature-kit.zip). The first runs the opening example. The second repeats the 256 fresh ponds, starting at pond 10001. Different computers can occasionally disagree on a close encounter.

```bash
node examples/pond.cjs 87
node examples/pond.cjs 10001 256
```

To run the browser version locally, serve `docs` over HTTP and open [the pond](http://127.0.0.1:8713/vivarium.html).

```bash
python -m http.server 8713 --bind 127.0.0.1 --directory docs
```

The [world](docs/pond-world.js), [private brain](docs/creature-brain.js), [paired replay](docs/pond-lab.js) and [drawing code](docs/pond-art.js) are separate. The [tests](tests/pond.test.cjs) compare the two copies before they move, check that an obstacle blocks light, and replay a visitor intervention from a save.
