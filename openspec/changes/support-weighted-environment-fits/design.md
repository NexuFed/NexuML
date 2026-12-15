# Realizing task distributions in direct PPO

## Context

`training/local_fit.py` already accepts complete versioned actors and whole-rollout frame budgets. `training/reinforcement.py` owns learner updates and collector synchronization; `evaluation/policy.py` and the Arena benchmark adapter can evaluate outside the trainer.

## Goals / Non-Goals

Exercise compatible heterogeneous tasks inside one bounded learning grant. Do not implement cross-client aggregation, arbitrary environment loading, remote collection or automatic physical deployment.

## Decisions

Use the common snapshot contract in [bounded local learning](../extend-bounded-fit-to-sample-views/design.md). A local fit accepts a complete numeric actor with verified observation, action and processor semantics. Remove the provisional global version parameter. The caller retains external identity and decides how to consume trained tensors.

For callers supplying a resolved allocation, validate task membership, permitted positive mass, units, widths, total counts and rollout geometry. Execute the supplied counts, preserving the original seed and budget. Never redraw client proportions or independently round an already assigned plan. Retain the standalone weight-to-quota helper for local callers. Return actual counts independently of the plan. No SDK or server dependency.

- Accept a trusted task set and a numeric subset/mix referencing only locally authorized definitions. Verify observation keys/ordering, processor, action units/limits, control semantics and goal contract before creating any environment. Count physical environment steps across vectorized instances, not agent actions, learner minibatches or optimizer steps.
- For reset-unit weights, choose the next task at reset; different durations make achieved transition ratios vary. For exact transition allocation, allocate whole compatible rollout slots/batches to tasks (stable rounding with requested, feasible and realized quotas), or reject a request the collector cannot realize. Never relabel reset weighting as transition weighting. Qualify an episode-count budget separately: specify whether to finish in-flight episodes and how trailing incomplete on-policy batches are handled; reject combinations that cannot satisfy termination and update semantics.
- Import exact actor/base version, synchronize every collector, initialize the approved local critic and optimizer policy, collect fresh data, then use the existing PPO update routine. In reset mode no state crosses clients or fits apart from shared actor tensors. Discard old on-policy rollouts on a new base even if private state is later recoverable. Return named actor, counts, stop reason and permitted summaries; no replay, critic or simulator snapshot leaves the operation.
- Use a single granted device/process group; do not invoke NexuML's standalone Ray launcher. Carry cancellation through the existing collector/environment disposal path, including initialization failure. Allocate evaluation resources separately; preserve training RNG, model mode and normalization.

## Risks / Trade-offs

- Native simulator teardown may differ from a toy environment → run both the unequal-length fixture and an actual Isaac reference before advertising that profile.
- Reward scales may differ across tasks → return per-task outcomes and denominators rather than presenting a pooled mean as generalization.

## Migration plan

Add the task-aware variant to the existing direct profile. Existing single-task fits keep their frame/receipt semantics; unsupported mixtures and placements fail explicitly.
