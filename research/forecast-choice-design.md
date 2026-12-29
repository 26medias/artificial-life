# Can a body learn which memory to trust before it needs a route?

[Artificial Life](../README.md) · [Plan 96 in the research log](README.md#96--can-an-animal-tell-which-kind-of-memory-will-help-it-navigate) · [Glossary of brains and memory](../GLOSSARY.md#brains-and-memory) · [Read the results](forecast-choice.md)

> A navigator has three ways to remember a place, from the current sensation alone to a record of how it got there. Before it gets hungry it can already check which kind of memory predicts what it will sense next.

A detail that distinguishes two similar places can divide the experience of a single place among many records. The [temporal context experiment](context-design.md) motivated this question. Its first eight fits included both gains and losses from adding one command and its preceding sensation. Specify a new comparison before creating the new worlds. Ask whether an individual can learn from how well its memories predict its next sensation, without knowing which places are alike or which nutrient it will need.

## Three memories, one experience

Give a body three [transition memories](routes-design.md) with 32 entries apiece. Each receives the same local sensory code. The first matches the **current** code alone. The second also uses the **preceding reading**. The third also uses that reading and its accompanying command, called **arrival**. Use the [same keys, thresholds and replacement rule](context-design.md) as before. Every memory sees the command that was actually issued. Each starts empty.

1. At a decision, look up what each memory expects after the chosen command, before seeing its consequence. Use the original sensory component of the stored destination key, normalized to unit length. If there is no recorded link, make no forecast.
2. On the next sensory frame, compare the forecast with the normalized code from the new reading. A cosine similarity of at least 0.96 is a hit. Score one point for a hit, subtract one for a miss, and leave the score unchanged when there was no forecast. Start with zero points. The forecast contains no intake, reserve, coordinate, site identity or experiment label.
3. When a store first empties, choose the memory with the highest cumulative score, including the prediction for the just completed movement. Break a tie in the order current, preceding reading, arrival. Use that memory until both stores are full again. While both stores are full, movement is uniform. The planner, memory types, comparison score, moment of choice and tie rule are supplied. The records and their reliability estimates are private experience.

The score rewards both making and getting predictions right. It assumes a wrong prediction is as costly as a correct one is useful. Its success at choosing a controller is uncertain. A memory with many correct sensory forecasts could still confuse the one place where a nutrient is available.

## Paired comparisons

Keep the [route task](routes-design.md) with 192 movements while full, two matched branches emptying opposite stores and six further movements. Preserve and score all starting sites. Compare the selected memory with forcing each of the three readouts for the entire need. Replay the whole trial with **96 slots in a single memory**, once per key type, to test whether allocating more slots to one representation is enough. The comparison holds the number of stored transitions fixed. Key widths, forecast buffers and computational costs differ.

For each world run the deployed selector and check its full action and intake sequence against the branch with its chosen memory forced. Record which memory won and compare with counting hits alone, ignoring misses. Also compute the choices that the first 16 or 64 predictions would have made, leaving every memory free to learn through all 192 movements. These additional comparisons use the observed actions of the corresponding forced readout. They change the evidence used to choose a memory.

As a control, assign the same marginal frequencies of chosen memories independently of the individual world, within the same body and encoder fit. Use the exact expectation of this random assignment over the three forced readouts. Pool the texture conditions for this comparison. It preserves how often each strategy is deployed while removing the connection to the body's own prediction history. No other body's readings enter a decision.

## New worlds and measurement

Use the twelve [frozen encoders](../results/routes/) in their original order. For each, draw 256 fresh worlds per body using the original route seeds plus 200,000. Use the plane, volume and directed network. For each world draw its materials independently at each site, then repeat with twelve and four textures assigned uniformly with replacement. Twelve is a new intermediate setting. Use identical exploratory paths, motor wiring, intakes and nutrient locations within each body across conditions. Use the same base noise and action streams. No fit is omitted or assigned to development.

The outcome is the fraction of tests in which the needed nutrient is absorbed within six moves. Average both needs within a world. Weight all worlds equally within a setting and all nine body and texture settings equally within a fit. The **primary estimate** is the selected score minus the best of the three fixed 32-slot readouts. Take the maximum of the three aggregate success rates separately in each fit. This gives the fixed comparison an advantage from seeing the outcomes. Report the same contrast against the best fixed 96-slot memory and against the independent assignment. Report choices, sensory hits, misses and coverage, the outcome by body and texture, and the effects of shortening the evidence or ignoring misses. Show all twelve primary differences.

Resample 12 whole matched fits 32,768 times with seed 407201 for pointwise 95% intervals. The same encoders have appeared in earlier studies. The new sampling tests fresh worlds drawn from related families. It does not test recovery after a change in these families during a life. No controller is fitted using the choices or their returns.
