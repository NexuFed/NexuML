# Bounded direct PPO with task sampling

Use the approved actor, manifest and `local_fit(..., budget={"frames": n})`
entry. The installed `isaac-so101-placement-ppo` reference declares three scene
choices. Pass `environment_sampling=EnvironmentSamplingSpec(unit="transition",
weights={"pick-place": 8, "push": 1, "stack": 1})` to allocate fixed vectorized
slots for the whole fit, including subsequent episode resets. Exact allocation
requires lane counts that realize the requested proportions; use
`rounding="largest_remainder"` to allow rounding with task-name tie-breaking.
For `unit="reset"`, use relative weights and draw each time a native lane
resets. A lane retains its goal until reset. Completed episodes count against
the ending goal, even when the simulator resets it to a different goal in the
same step. The transition budget must still contain complete rollout batches.

Providers that support changing environments between batches can instead take
`environment_tasks`, a mapping of permitted names to installed definitions.
That path allocates whole rollout batches and supports transition weights only.
Isaac rejects combinations that require reopening a different native scene.
Episode-count budgets are unsupported.

For a fixed scene, a coordinator can provide `planned_lanes` with the
requested weights. The learner checks that every lane is assigned to an
authorized task, then uses those counts without reallocating. Reset sampling
and allocation across separate environments do not take assigned lanes.
Scene tests exercised zero-slot goals and invalid totals. A fixed-lane fit
from installed wheels on the unchanged Isaac image realized 1,200/150/150
transitions over 3 rollouts, 12 optimizer steps and 10 completed episodes.
Receipt: `/tmp/opencode/n255-assigned-lanes-isaac.88w3wk/receipt.json`.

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

## Mixed-goal native collection

The same workstation profile ran three 500-transition rollouts in ten slots
with twelve optimizer steps. The fixed-slot run verified 1,200/150/150
transitions for pick-place/push/stack. The reset-weighted run requested 50/30/20,
observed 11/7/2 resets and 870/480/150 transitions, and completed 6/3/1
episodes respectively. Those shares differ because resets and interactions
use different denominators. The reset-weighted fit and three independent
fixed-slot actor evaluations returned through their owned rollout scopes
and exited normally.

Separate native processes received SIGINT immediately after allocating the
environment and after the first real transition. Both ran the device
settlement hook, returned exit code `1` without a fit result, and released
the GPU to `44 MiB` idle without a forced container stop. Interruption
during native close itself remains unqualified. The close failure control
injects a failed Kit close in the process fixture and verifies that the
original failure is preserved and the scope resets. The installed
runtime/process gates also rechecked SIGTERM environment and logger
unwind, before the owning process closes the app.

## Installed 20-lane snapshot boundary

Independent isolated processes used NexuML `86ff005e` and the
NexuLibrary `8072e2b` reference wheels on Isaac Sim 6.2.0 / Isaac Lab
3.0.0, RTX 4080 SUPER, with no federation packages. The first
`local_fit_manifest` and `local_fit` call loaded actor `f05a00e18f32…`
and returned `196f90c25913…`. The second call accepted that result as a
different base and returned `1d5dbb51af65…`. Both calls supplied
`EnvironmentSamplingSpec(unit="transition", planned_lanes=...)` and
`budget={"frames": 2560}`; neither supplied a global version. The
pick/place and push rotations realized `2048/256/256` on their
respective primary/secondary goals, in one 128-step rollout and 40
optimizer steps per fit. The [installed NexuFL three-client run](
https://github.com/NexuFed/NexuFL/blob/2f10e52b/openspec/changes/federate-environment-workloads/verification.md#installed-three-client-local-ppo)
exercised the same API and all three rotations, including stack.
The existing scene and local-fit tests retain rounded, infeasible,
zero-slot, reset and unequal-duration controls.

A third process strictly loaded the second full actor. Its per-goal
returns were `0.066870` pick/place, `6.060249` push and `0.121588` stack;
each goal had 0/1 successes and 1/1 native truncations. The owned container
exited zero and was removed. These runs exercise fit, reload and release;
they do not establish deterministic CUDA continuation or policy gain.

## Exclusive-goal control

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
baseline. The later mixed-scene runs above verified normal completion and
interruption during initialization and collection.
