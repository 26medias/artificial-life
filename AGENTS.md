# Working on Artificial Life

Read [MISSION.md](MISSION.md) at the start of each work session. It is the project reference for scope and research priorities. The README describes what exists today. Preserve the distinction between the mission and current experiments.

## Recurring direction checks

Check the current plan against the mission at the start of a task, before expanding scope or changing architecture, at each experiment or implementation milestone, and before reporting results. During longer work, repeat the check about every 30 minutes of active work even if no milestone has been reached.

1. What general capability or falsifiable research question does this work advance?
2. Which assumptions belong to a particular body, environment, task or visualization? Would changing the organism or world require rewriting the core?
3. Does the organism sense its surroundings through its own receptors before selecting what matters? Is privileged simulator knowledge leaking into the policy?
4. Are we measuring a strategy the organism could discover, or supplying that strategy through rules, labels or rewards? What would distinguish the explanations?
5. What evidence supports the claim, and what is still untested? Separate programmed behavior, offline training, lifetime learning and inheritance.

Apply the questions relevant to the task. If the work has drifted, correct the plan and continue with the most useful aligned step. Keep experiment-specific features in their own adapters. Favor reusable mechanisms and informative tests over expanding a showcase for its own sake. A targeted experiment, bug fix or explicit user request can be valuable without introducing a new abstraction.

Keep routine checks lightweight. Mention significant changes of direction and remaining limitations in progress updates and handoffs. Update the mission when the user changes the goal. Keep provisional design choices and experiment results in their own documentation.
