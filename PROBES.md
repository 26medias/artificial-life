# Can an agent change where it’s going?

**Two copies of one agent remember the same meals. One needs the first nutrient. The other needs the second. Where do they go?**

Imagine passing a fruit tree and a water hole on a walk. Later, thirst and hunger might send you back in different directions. In this test the two sites have gone empty, so a creature cannot simply follow a smell.

An **agent** is whatever makes the decisions. You can test a trained brain, a rule you wrote, or the examples here. The agent gets six free moves. We record whether it crosses the old site of the nutrient it now needs before crossing the other one. Merely following the most recent path can look like a return. A balanced test of both needs scores that rule at zero.

[Try it with Fern in the browser](https://26medias.github.io/artificial-life/returns.html) · [Look up a term](https://26medias.github.io/artificial-life/glossary.html) · [About Artificial Life](https://github.com/26medias/artificial-life)

[**Download the small Python kit**](https://26medias.github.io/artificial-life/return-test.zip) · [Read the study](https://github.com/26medias/artificial-life/blob/main/research/sites.md) · [Exact design](https://github.com/26medias/artificial-life/blob/main/research/sites-design.md)

## Run it in under a minute

Use Python 3.11 or newer. Everything here runs with the standard library on CPU. From the repository or the extracted kit, run these commands.

```bash
python -m examples.site_agent
python -m alife.probes.sites --seed 927104 --count 64 --shape diagonal --dimension 3
python -m alife.probes.approaches --seed 947104 --count 64
```

The [example](examples/site_agent.py) compares continuing straight, going back to the last meal and going to the site of the nutrient that is currently low. These are programmed controls. The first two have zero mean score for each approach. One can still reach a former site every time. The third estimates the movement caused by each command and integrates noisy displacement since each meal.

## Bring another agent

The entire main test lives in [one file](alife/probes/sites.py). The [variant](alife/probes/approaches.py) changes how the agent arrives at the release point. Supply a factory that accepts the number of spatial dimensions and returns a fresh callable for a single life. The callable gets one immutable `Reading` and returns a Python integer between 0 and `2 * dimension - 1` inclusive. Keep private memory inside the fresh callable. It can use parameters shared across lives.

```python
from alife.probes import approaches, sites

def build(dimension):
    def step(x):
        # Replace this uniform rule with your policy.
        return max(range(2 * dimension), key=x.draws.__getitem__)
    return step

print(sites.evaluate(build, seed=42, count=32, dimension=2, shape="opposite"))
print(approaches.evaluate(build, seed=43, count=32))
```

| Reading | Meaning |
|---|---|
| `previous` | Index of the command actually executed on the prior step. `None` at birth. |
| `motion` | Measured displacement since the previous decision. Zero at birth. The sensory axes remain fixed for a life. |
| `intake` | Two pulses on the steps after meals, one per nutrient channel. During free movement both stay zero. |
| `internal` | Two fractional reserves measured before the decision. |
| `texture` | Twelve chemical readings. This test uses a spatially uninformative background with noise. |
| `draws` | Independent action quantiles, one for each motor option. Use these for randomized decisions to keep paired comparisons matched. |

Each body gets a new random orientation and ordering of commands. It has four possible movements in the plane or six in a volume. Each moves .75 units before disturbance. The sites have radius .5. The host begins by guiding the body through every motor command, then both meals and the release point. The policy still processes each frame. The host overrides its proposed commands during this phase. Use `previous` to learn what movement was actually executed.

At release one reserve becomes .5 and the other .875. After that the host executes the agent's choices. No new contact information enters its state, even if it visits a site. The timing of the two meals, site positions, route name, release flag, nutrient assignment and target are unavailable to the callable. Keep the test generator outside the agent.

## Read the results

Each physical situation gives four lives from the two possible assignments of nutrients to sites and two possible needs. Within each assignment, the two lives differ only in the intervention on current reserves and consequences of their subsequent actions. A stochastic agent should use the supplied draws or preserve the same independent random stream in the copies.

- `correct` and `wrong` give first-entry rates across all lives. `miss` and `tie` stay in the denominator. The score is `correct - wrong`, from −1 to +1.
- `both` gives the fraction of need pairs where both copies arrive at the site they need first. `opposite` counts pairs in which both go to their respective wrong site.
- The three-approach test also gives `first_site` and `second_site`, the fractions that reached the older and more recent locations first, independent of current need.

The main layouts are `opposite`, `diagonal` and `corner`. The three alternate approaches take the same two opposite sites on a plane. On `forward` the final guided movement points at the older site. On `reverse` it points at the newer one. On `side` it is perpendicular to the line between them. All three routes end at the same point with the same intake times. They differ in how the body got there.

A score says how the agent behaved **after guidance**. It cannot establish that the agent would spontaneously find either site. Keep trained model seeds separate from test seeds and report variation across independently fitted models. For a fair comparison, use the same world seeds across agents, fresh memory for each life and a separate set of seeds to choose hyperparameters.

The published setup uses 512 situations per fit and layout. For fit `227104`, the opposite plane uses seed `927104`, the diagonal plane uses `928104` and the alternate approaches use `947104`. Add 10,000 to a main seed for the volume. The [full PyTorch adapter](https://github.com/26medias/artificial-life/blob/main/alife/analysis/sites.py) accepts the same readings in batches and checks the geometry independently.
