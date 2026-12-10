# A sample-view operation on the existing learning session

## Context

`src/nexuml/training/local_fit.py` verifies ordered semantics, exact initial tensors and trainable roles, but its dataset recipe validation assumes one complete on-disk episode source. `NexuSession.fit()` owns a fit; `run()` additionally validates/finalizes/tests. `data/module.py` is the split/loader seam. Do not relax the existing episode authorization to squeeze CIFAR through it.

## Goals / Non-Goals

Expose a standalone, numerical operation with an explicit lifetime. No second optimization loop, arbitrary remote datasets, implicit finalization, persistence claim or dependency on NexuFL.

## Decisions

- Offer a public bounded-session context using `NexuSession` and the existing learning module. Illustrative target:

  ```python
  with NexuSession.bounded(installed_recipe, device=device) as session:
      result = session.fit_view(initial_tensors=base, model_manifest=manifest,
                                view=train_view, budget=Epochs(1),
                                optimizer_mode="reset", seed=seed)
  report = evaluate_view(installed_recipe, accepted_snapshot, held_out_view, seed=eval_seed)
  ```

  Keep existing `local_fit` source-compatible. Share its numeric/key/role/finite validation; add an explicit authorized sample-view alternative rather than hardcoding CIFAR. A new operation rebinds and validates the incoming base atomically. No separate unguarded setter for a half-initialized session.
- A view pins source revision and split plus ordered, distinct split-local positions or a trusted reference to them. Validate membership before loading; preserve loader, transforms and sampler behavior within that scope. Sampler draws may repeat if the approved recipe specifies replacement; duplicate *ownership indices* are invalid. Keep eligible cardinality distinct from actual visits including repeated epochs and final partial batches.
- Use a fresh bounded trainer with recipe optimizer/scheduler per reset. Resolve an epoch count with optional max-step cap versus an exact optimizer-step operation (reject impossible completion or explicitly report shortfall). Track optimizer updates rather than assuming one per minibatch. Scope/seed shuffling, workers and RNG to the operation. Record LR progression, counters, result state and stop reason. Fail early on learning-sensitive callbacks, mutable buffers or lifecycle settings without a qualified bounded meaning. Disable standalone export/logging/final tests and validation-only side effects; never silently strip essential hooks.
- Independent dataset evaluation uses the recipe's inference/metric lifecycle on a specified snapshot and view, with fresh metric/RNG state; do not call fit or `run()`. Aggregate metrics at their declared scope. Context exit and exceptions close all owned data workers/iterators and free device references. An interrupted candidate is never returned as complete.

## Risks / Trade-offs

- Native and prepared reader order can differ → verify split-relative identity and probe actual tensors at the consumer.
- Constructing trainers per fit has overhead → cache only immutable verified assets initially; measure retained memory and time before allowing warm mutable reuse.
- Ordinary checkpoint resume can overwrite external tensors → reject optimizer continuation until `recover-bounded-learning-state` qualifies it.

## Migration plan

New explicit entry point/view variant; standalone `run`, existing episode and actor fits keep their defaults. Introduce with a deterministic supervised fixture and then the matched CIFAR recipe. Older callers do not receive shortened or silently altered fits.
