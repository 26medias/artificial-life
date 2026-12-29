# Can an inherited visual controller spread in a population?

[Artificial Life](../README.md) · [Study 54 in the research log](README.md#54--does-a-better-view-of-motion-help-a-family-survive) · [Glossary of evolution](../GLOSSARY.md#evolution)

> A more informative eye could matter in a single escape and still make little difference to a family. Here animals share space, compete for food and leave children with the same kind of eye and an empty memory.

In a shared habitat, the lineage with a four-image eye accounted for **57.3% of all time lived**, averaged across paired worlds and seven new controller pairs. It led in every follow-up pair. The controller pair we used to try out the experiment went the other way, with 46.0% for the four-image lineage.

[Design and pilot](competition-design.md) · [Training before transfer](escape.md) · [Population code](../alife/experiments/competition.py) · [Counts by world and census](../results/competition/)

![Growth in the advantage of the four-image lineage, results for individual pairs and extinction in single-controller populations](../results/competition/competition.png)

## Inherit a controller, start a new memory

We took two [controllers trained in isolation](escape.md) and sent them into a world of drifting surfaces. Now there were no aimed releases. Other bodies could block light or reach a surface first. Each resident had to find enough energy to live and have children. At most 16 could live together. Even a well-fed resident died at 250 ticks.

Both controllers had working memory. One processed four retinal images together. The other processed the latest image alone. Both had learned to use skin contact to update private associations. A child inherited its parent's complete controller, including its trained motor weights. The child began with empty private memories. No further optimization or mutation occurred.

This tests selection between trained alternatives. It cannot show that a temporal eye arose by mutation or that the eye alone caused the advantage. Neither controller saw a lineage label, energy count, position, distance or relative velocity.

## Compete for the same surfaces

Start with four of each type. Count one tick per living resident, including founders and all descendants. For each world divide the difference in those counts by their sum. Average over the two assignments of controllers to the same starting positions, then over 128 worlds and finally across fitted pairs. This gives an equal vote to a world that dies out early. A difference of zero gives each type half the time lived.

At the original movement price, the lead grew from .6 percentage points after 125 ticks to 2.1 after 250, 7.1 after 500 and **14.5 after 1,000** [10.0, 18.6]. The last value corresponds to a 57.3% share for the four-image type and 42.7% for the snapshot type. Intervals use 32,768 paired resamples of the seven follow-up training pairs. The earlier pilot pair was held apart as specified. Including it gives an 11.7 point lead.

| Per world through tick 1,000 | Four, cost .016 | Single, cost .016 | Four, cost .004 | Single, cost .004 |
|---|---:|---:|---:|---:|
| Total time lived | 4,704 | 3,404 | 5,901 | 3,810 |
| Ticks with at least one carrier | 879 | 766 | 934 | 803 |
| Births | 17.10 | 10.76 | 22.75 | 12.43 |
| Residents at final census | 3.83 | 1.66 | 6.03 | 2.27 |
| Active steps | 1,220 | 581 | 1,445 | 664 |
| Gains | 95.90 | 61.00 | 112.43 | 65.07 |
| Injuries | 76.80 | 51.60 | 92.52 | 55.56 |
| Only this type left | 44.3% | 17.9% | 44.0% | 12.5% |

Both lineages were present together for 677 ticks on average at the original price. At the final census both remained in 26.4% of worlds and neither remained in 11.4%. With cheap movement, both remained for 748 ticks on average, both finished in 39.6% and neither finished in 3.9%.

**Making movement cheaper widened the lead.** At a quarter of the original price the advantage was 19.8 points [15.5, 24.2], up 5.2 points [2.7, 7.5]. In the earlier short lives the four-image actor had moved less. In the mixed population at the training price, active steps divided by time lived were 25.9% for four images and 17.1% for snapshots. Both gains and injuries were more frequent per tick for the four-image lineage. It would be misleading to explain this result simply as escaping more impacts.

## Can each population persist on its own?

Give every resident the same controller and use the same initial conditions. Each row includes extinct worlds. The last two conditions change how the trained four-image controller operates throughout life.

| Controller | Total time lived | Births | Final residents | Active steps | Gains | Injuries | Extinct |
|---|---:|---:|---:|---:|---:|---:|---:|
| Four images | 8,501 | 29.70 | 6.21 | 2,185 | 170.1 | 138.3 | 6.9% |
| Single image | 7,474 | 24.74 | 4.27 | 1,284 | 136.3 | 113.3 | 17.6% |
| Four copies of current image | 8,168 | 27.88 | 5.52 | 1,501 | 154.9 | 133.2 | 12.2% |
| Private recall and plastic map muted | 8,366 | 28.29 | 5.37 | 196 | 141.3 | 141.6 | 7.8% |

The intact four-image populations gained 1,027 resident ticks [635, 1,407] compared with the single-image populations. Replacing history with copies of the current image cost 333 [169, 517]. Muting two association pathways cost only 135 [13, 277]. The latter residents moved on just 2.3% of decisions. An almost stationary body could still receive enough contacts in this dense habitat. The estimated difference in extinction between intact and muted populations was −.9 points [−3.0, 2.0].

With a common controller and arbitrary founder labels the two labels' shares differed by −.7 points [−2.8, 1.5] for four images and −.3 [−1.8, 1.0] for single images. The small [implementation tests](../tests/test_competition.py) also exchange those labels, checking that the physical history stays fixed.

## Every controller pair

| Seed | Difference in shares at .016, points | At .004 | Total time, four alone | Single alone | Repeat present | Mute associations |
|---|---:|---:|---:|---:|---:|---:|
| 161011, pilot | −8.1 | −10.5 | 7,898 | 8,328 | 7,957 | 8,384 |
| 161017 | 20.2 | 19.3 | 8,320 | 6,733 | 7,525 | 8,249 |
| 161029 | 21.1 | 29.9 | 9,030 | 7,804 | 8,530 | 8,560 |
| 161037 | 9.0 | 11.8 | 8,956 | 8,741 | 8,900 | 8,812 |
| 161049 | 3.7 | 12.3 | 8,721 | 8,252 | 8,455 | 8,690 |
| 161061 | 18.1 | 23.7 | 8,341 | 6,600 | 8,014 | 8,021 |
| 161071 | 14.0 | 21.9 | 7,651 | 6,907 | 7,337 | 7,715 |
| 161079 | 15.7 | 19.5 | 8,489 | 7,282 | 8,411 | 8,513 |

These actors learned without neighbors. The [population training experiment](residents-design.md) asks whether experience with other bodies changes competitive performance.

## Reproduce

The audit reads the [frozen policies](../results/escape/policies/), validates the census records and reconstructs the [summary](../results/competition/summary.json). A new simulation writes to `runs/competition` by default. Use `--device cpu` to run without CUDA.

```bash
python -m alife.experiments.competition --out results/competition --audit
python -m tools.plot_competition
python -m alife.experiments.competition --device cuda --resume
```

---

**Related experiment** · [Does training with visible neighbors help in a crowd?](residents.md)
