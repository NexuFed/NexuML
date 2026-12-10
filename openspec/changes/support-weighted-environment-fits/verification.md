# Bounded direct PPO with transition quotas

Use the existing approved actor, manifest and `local_fit(..., budget={"frames": n})`
entry. The operator provides `environment_tasks`, a mapping of permitted names
to installed definitions. `environment_sampling=EnvironmentSamplingSpec(
unit="transition", weights=...)` selects among them. Exact quota allocation is
the default. For budgets that cannot represent the exact proportions in whole
rollouts, request `rounding="largest_remainder"` to use stable task-name
tie-breaking. Sampling and actor initialization use the fit seed. Episode-count
budgets and reset-unit weights are not supported by this slice.

Preflight checks the actor and action/observation/critic contracts, placement,
and each scheduled segment before opening collectors. One learner applies the
existing PPO update. Its receipt separates planned and actual transitions,
completed episodes, rollout batches, and optimizer steps. One collector owns a
task at a time; it closes before any switch. The caller still owns native job
scope and persistence. The numeric result is full actor state.

Two CPU fixture tasks used 128 transitions each, one rollout per task, with 64
versus 32 episode completions. A second fit loaded the first fit's actor as its
exact base, started at zero learner steps, and collected another 256 transitions.
Fresh held-out evaluation completed two episodes without changing the actor or
PyTorch RNG. Injected setup, rollout and close failures returned no update and
left no fixture runtime live.

Isaac's native job scope binds one environment definition and cannot reopen
another scene between batches. Its provider rejects mixed definitions before
allocation. Native multi-goal collection needs task selection inside one
installed scene. Reset weighting and native interruption qualification remain
open.

The exclusive SO-101 stack reference ran with Isaac Sim 6.2.0, Isaac Lab 3.0.0
and an RTX 4080 SUPER. It used eight environments, 128 transitions, one rollout,
two minibatch updates and four optimizer steps; the actor digest changed to
`717fc5302ff68731c93f78ce27138f2c3d1bec6f6fe5873ed5cbd47b28b8badd`.
Independent evaluation of that snapshot ran two 120-step episodes with seed 122.
Both timed out; mean final goal distance was `0.091383 m`. This verifies a
weighted invocation and evaluation, with no evidence of transfer.

A repeat produced actor digest
`31b666e9bbbce51928c789da6c7b726c0b3aca6d45aa65d591b736aa9476856a`
with the same training counts. The trained and matched base actors each timed
out in both evaluation episodes. Mean return was `0.144106` for the trained actor
and `0.110875` for the base; mean final goal distance was `0.091383 m` in both.
The proof containers exceeded the harness deadline after reporting fit and
evaluation results. Their logs also contain native Hub startup retries. Both
containers were stopped and removed. Device use returned to the `44 MiB` idle
baseline; graceful native completion and interruption remain unqualified.
