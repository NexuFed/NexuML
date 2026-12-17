# A sample-view operation on the existing learning session

## Context

`src/nexuml/training/local_fit.py` validates input ordering, initial tensors and trainable roles. Its sample, episode and interactive operations need the same federation-independent state boundary. Keep split authorization in `data/module.py`. Use `NexuSession.fit()` for bounded training and reserve `run()` for the complete standalone lifecycle.

## Goals / Non-Goals

Expose a standalone, numerical operation with an explicit lifetime. No second optimization loop, arbitrary remote datasets, implicit finalization, persistence claim or dependency on NexuFL.

## Decisions

### Remove federation concepts at the API boundary

Use the existing session and numerical handoff across sample, episode and interactive learning. Provide one bounded lifecycle with typed inputs for each operation. Consolidate redundant wrappers that only forward arguments. Reuse `NexuSession`, existing Lightning modules, the normal policy/collector and independent evaluators. Keep normal train, resume, export, evaluate and play behavior. A fresh operation may create a fresh trainer.

Delete `global_version` from local fit, actor and sample manifests, checkpoint helpers, evaluation and public examples. Validate the numeric snapshot itself using its digest, tensor roles, ordered routing, processor and physical semantics. Use an opaque local snapshot identifier only when necessary. The caller retains any external version association. Update all callers, schemas and tests together. Never silently reinterpret old manifest hashes. Preserve independently verifiable integrity on the replacement path.

Remove `proximal_weight`, `_bind_proximal_objective` and dedicated proximal reference fields from local fit and Lightning. Let a trusted in-process caller supply a generic differentiable loss contribution using the ordinary objective extension mechanism or its smallest necessary extension. The caller supplies the implementation and any detached reference. Apply it on the training device to the selected trainables before backward, using the existing optimizer. Expose primary, auxiliary and total losses separately with declared reductions. Zero or absent terms preserve ordinary behavior, invalid inputs fail before reads where knowable, and nonfinite contributions prevent updates. Nothing executable is loaded from a numeric request or checkpoint. No method registry or federation dependency belongs here.

The SDK returns validated trained tensors, numerical metrics, realized consumption and optional local checkpoint handles. It does not choose uploads, compute transport deltas, mix or aggregate participants, interpret roles or decide acceptance. No server, worker registration, client IDs or rounds are required. The NexuFL client binds those concerns outside this package.

### Keep the bounded interface small

Keep the public numerical fit, manifest, evaluation and checkpoint entry points.
In `src/nexuml/training/local_fit.py`, separate shared snapshot and tensor validation
from dataset execution and interactive collection. Reuse existing data, session,
evaluation and continuation modules. Extract internal functions or focused modules
only where this removes duplication or makes an ownership boundary explicit.
Keep one definition of each invariant. Preserve numerical ordering, caller-facing
imports, digest semantics, optimizer ownership, RNG isolation and close behavior.

Verify equivalent inputs and outputs for supervised samples, capped demonstration
windows and fresh PPO transitions. The caller chooses what to transmit and how to
aggregate it. No method, client, campaign or server identifiers enter this API.

### Settings, sources and runtime

Expose supported local input modes, budgets, overrides and state behaviors through the existing public numerical interface. The installed caller maps these to its own capabilities. Preserve explicit optimizer and scheduler settings, ordering, seed, sampler, batch size, LR and stop semantics. Support source-native generation under bounded work without assuming every source has an index or known length. Provide an optional source-owned description of readable roots and required files for relocatable finite sources. Keep placement, copying and credentials outside the training API. Verify split identity after relocation.

Classify buffers by declared semantics. Preserve immutable values, support explicit locally retained state, and return declared numeric state for the caller to handle. Keep unqualified mutable buffers rejected. Test an actual buffered model as well as GroupNorm.

Public images provide compatible generic training or robotics dependencies. Operator-provisioned scenario projects and their dependencies are discovered in the running environment. Keep private source, datasets and credentials outside public layers. Remove fixed software dependencies, mandatory lock consumption and development Git sources from the affected profile. Record actual resolved packages and hardware for attribution. Preserve artifact integrity, real device qualification and existing release controls. Do not fork the ongoing standalone robotics runtime or add an installer to training.

### Bounded operations

- Use `local_fit` as the bounded entry point. It owns a fresh `NexuSession` and the existing learning module within each call:

  ```python
  result = local_fit(trusted_recipe=installed_recipe, initial_tensors=base,
                     model_manifest=manifest, sample_view=train_view, sample_scope=train_scope,
                     budget={"epochs": 1}, device=device, seed=seed)
  report = evaluate_view(installed_recipe, snapshot, held_out_view, sample_scope=test_scope,
                         model_manifest=test_manifest, seed=eval_seed)
  ```

  Keep one public bounded operation per supported input and migrate the provisional API in place. Share the existing finite-value, key and role checks. Authorize sample views independently of episode sources. A new operation rebinds and validates the incoming base atomically. No separate unguarded setter for a half-initialized session.
- A view pins source revision and split plus ordered, distinct split-local positions or a trusted reference to them. Validate membership before loading; preserve loader, transforms and sampler behavior within that scope. Sampler draws may repeat if the approved recipe specifies replacement; duplicate *ownership indices* are invalid. Keep eligible cardinality distinct from actual visits including repeated epochs and final partial batches.
- Use a fresh bounded trainer with recipe optimizer/scheduler per reset. Resolve an epoch count with optional max-step cap versus an exact optimizer-step operation (reject impossible completion or explicitly report shortfall). Track optimizer updates rather than assuming one per minibatch. Scope/seed shuffling, workers and RNG to the operation. Record LR progression, counters, result state and stop reason. Fail early on learning-sensitive callbacks, mutable buffers or lifecycle settings without a qualified bounded meaning. Disable standalone export/logging/final tests and validation-only side effects; never silently strip essential hooks.
- Independent dataset evaluation uses the recipe's inference/metric lifecycle on a specified snapshot and view, with fresh metric/RNG state; do not call fit or `run()`. Aggregate metrics at their declared scope. Context exit and exceptions close all owned data workers/iterators and free device references. An interrupted candidate is never returned as complete.

## Risks / Trade-offs

- Native and prepared reader order can differ → verify split-relative identity and probe actual tensors at the consumer.
- Constructing trainers per fit has overhead → cache only immutable verified assets initially; measure retained memory and time before allowing warm mutable reuse.
- Ordinary checkpoint resume can overwrite external tensors → reject optimizer continuation until `recover-bounded-learning-state` qualifies it.

## Migration plan

Change the NEX-255 branch only. Preserve standalone behavior and validated actor/episode semantics while migrating all numerical callers and the companion client together. Delete the superseded paths once the replacements pass, without retaining public aliases. Use deterministic supervised, episode and actor fixtures before the matched reference and hardware checks. Coordinate later integration with `rg/clean_robotics` separately.
