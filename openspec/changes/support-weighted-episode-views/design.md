# Sampling authorized demonstration episodes

## Context

`library/src/nexuml_library/data/lerobot.py` already reads split-preserving episodes, temporal windows and padding masks. `local_fit` already checks complete episode authorization and frozen state. Label-based weighted sampling is not a task-aware temporal selection contract.

## Goals / Non-Goals

Use the native data pipeline for weighted episodes/windows. Do not repartition sites, return private episode content or add a new IL/VLA trainer.

## Decisions

- Resolve a typed view inside an installed source: version, eligible whole episodes, task mapping, split, unit, weights, seed, replacement/shortfall and budget. Intersect with approved local scope before deriving windows; feed indices through the existing window/mask and training-statistics code. Bind normalization to the approved training cohort; never use held-out statistics. Public/private library authors supply task behavior and metadata, not content hashes by hand.
- For episode-unit sampling, choose a task then an eligible episode using the documented draw rule; track completed/partial episodes and consumed windows. For window-unit sampling, select within that task's eligible windows. Two windows with different padding are not two physical transitions. Reject negative/nonfinite/all-zero weights, forbidden tasks and absent positive mass. With replacement honor only the approved scope; without replacement stop/reject under the stated rule. For exact finite quotas, use largest remainders with stable task-ID tie order; for stochastic modes expose the seed and observed proportions.
- Keep numerical role selection in the common manifest: complete actor or pipeline, trainable names, frozen parameters and immutable buffers. Compare frozen values before/after, return the existing full validated state and let the caller extract its admitted subset. The optimizer sees only declared trainables. Independent reloaded policy evaluation reuses the established held-out evaluation path.

## Risks / Trade-offs

- Re-encoding or deriving two index sets from one trajectory defeats ID-only checks → require source lineage/content-group decisions before sampling; the Library reference owns dataset audit evidence.
- Window length or task prevalence can mask bias → test unequal-length episodes and padding, publish intended and realized counts under their original units.

## Migration plan

An unweighted complete binding follows the existing order and receipts. Admit a weighted binding only for a source/loader that supports its unit. Qualify against NexuLibrary's SO-101 reference without making it a mandatory dependency.

### Small imitation learning control

Use the existing push behavior cloning recipe on disjoint approved training views.
Request 16 windows without replacement per view, with a two-step cap. Verify observed
reads and counts, preserve full numerical state locally and evaluate separately.
Mixed-task sampling remains a regression check. Software acceptance depends on correct
sampling, updates and reload. Further ACT, SmolVLA and WAM research is independent.
