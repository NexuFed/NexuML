# Tasks

## 1. Bounded view and numeric base

- [x] 1.1 Add a trusted sample-view option beside the existing complete-episode and interactive bindings in `training/local_fit.py`. Test correct split ordering plus stale, forbidden, duplicate and out-of-range indices.
- [x] 1.2 Bind the view through `data/module.py` without bypassing transforms; compare sample identities, labels, partial batches and train/eval membership with direct reader output.
- [x] 1.3 Reuse manifest validation and role import/export; test two different supplied bases and reject nonfinite, incompatible or mutable undeclared state before optimization.

## 2. Native operations

- [x] 2.1 Expose bounded open/fit/close around the existing `NexuSession` fit lifecycle. Test reset optimizer/scheduler and operation-relative epoch/step limits, including a capped epoch, exact optimizer-step count, eligible cardinality and actual visits.
- [x] 2.2 Specify which learning hooks remain active and reject unsupported callback/checkpoint or validation-driven behavior; assert no final test, post-train mutation or hidden validation inside the bounded fit.
- [x] 2.3 Expose independent snapshot/view evaluation; compare probe predictions and aggregate metrics to standalone inference. Insert a report between fits and verify identical next-update state on a deterministic profile.
- [x] 2.4 Exercise exception, cancellation and repeated close; check resource counts return to baseline and no partial successful result is emitted. Document a runnable public example using only NexuML.

## 3. Conventional demonstration

- [x] 3.1 Run the existing classifier over two distinct externally selected sample views, then evaluate held-out rows. Record actual base/result changes and counters; rerun standalone, episode, actor and policy-evaluation regressions.
