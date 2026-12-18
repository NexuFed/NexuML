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

## 4. Revise the bounded API before expanding its consumers

Earlier checks describe the original implementation. Requalify all modified paths. Coordinate with NexuFL `integrate-native-nexuml-fedavg` on its feature branch only.

- [x] 4.1 Characterize current standalone, sample, episode, interactive and checkpoint behavior. Remove `global_version` and federation-only fields from the API, receipts and manifests. Migrate callers, tests and docs. Verify wrong base, processor, routing, units and role failures still occur before work.
- [x] 4.2 Replace special proximal arguments, Lightning fields and loss branches with ordinary local differentiable objective composition. Use a generic independent fixture for separate reference and starting tensors, nonzero gradients, zero identity, frozen parameters, invalid inputs and device movement. Keep the actual federation regularizer in the NexuFL client.
- [x] 4.3 Consolidate pass-through session wrappers where redundant. Expose supported operations and settings without signature inspection. Test defaults and overrides, exact and capped work, shuffle order, partial batches, scheduler stepping, loss reductions and reset versus continuation. Prove ordinary standalone behavior with no federation package installed.
- [x] 4.4 Support an installed generator and a relocatable finite source using public source contracts. Verify stable identity and invalid bindings. Test immutable, locally retained and explicitly returned buffers on a buffered model. Preserve fail-closed handling for unsupported state.
- [x] 4.5 Remove the affected runtime profile's mandatory dependency locks, source refs, exact version gates and lock-only CI/documentation steps. Verify clean compatible resolutions, build and import tests, dependency inventory and external scenario discovery on generic and applicable robotics profiles. Keep native platform checks and unaffected workflows intact.
- [x] 4.6 Run all affected numerical, standalone, packaging and independent evaluation suites. Record measured results and actual environments. Check the client integration against the public API without modifying the separate `rg/clean_robotics` workstream.

## 5. Simplify the shared numerical boundary

- [x] 5.1 Characterize the public operations in `training/local_fit.py` before refactoring. Separate common manifest/state checks from dataset and interactive execution. Remove redundant wrappers and repeated conversions. Preserve the public surface, snapshot identity, existing training loops and independent evaluation. Keep package compatibility capability-based.
- [x] 5.2 Check standalone and installed parity for a sample view, capped private episode windows and a supplied whole-lane plan. Reuse the weighted episode, environment and deterministic checkpoint suites for coverage. Verify seed isolation, stopping reason, private state, unchanged frozen tensors, independent reload and release without importing a federation package. Link compatible prior evidence for unaffected tasks in section 4.
