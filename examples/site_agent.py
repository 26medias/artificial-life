"""Example external agent for the portable return test. No package dependencies."""

from alife.probes import approaches, sites


def make_agent(dimension):
    """A deliberately simple negative control that remembers one command."""
    moves = 2 * dimension

    def act(reading):
        if reading.previous is None:
            return 0
        # The host may have executed a different command while guiding us.
        # Move on using the last command that actually ran.
        assert 0 <= reading.previous < moves
        return reading.previous

    return act


def run():
    for name, build in (
        ("Keep moving", make_agent),
        ("Most recent", lambda d: sites.Reference(d, "last")),
        ("Current need", lambda d: sites.Reference(d, "scarce")),
    ):
        rows = approaches.evaluate(build, seed=947104, count=64)
        print(name)
        for path, row in rows.items():
            print(
                f"  {path:8}  earlier {row['first_site']:6.1%}  "
                f"later {row['second_site']:6.1%}  both correct {row['both']:6.1%}  "
                f"score {100 * row['score']:+6.1f}"
            )


if __name__ == "__main__":
    run()
