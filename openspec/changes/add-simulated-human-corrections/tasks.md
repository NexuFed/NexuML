# Tasks

## 1. Qualify repeated takeover

- [ ] 1.1 Select a frozen competent policy and record unassisted outcomes on predefined starts. Document the upstream LeRobot collection compatibility probe and remaining adapter needs.
- [ ] 1.2 Exercise two operator takeovers in simulation. Verify alignment, pause, recovery, correction and explicit return using timestamps and authority traces.
- [ ] 1.3 Inject an in-flight inference result, queued chunk, input loss and reset. Assert no stale command is emitted and resumption starts from current state.

## 2. Preserve labels and train corrections

- [ ] 2.1 Round-trip legacy suffix and multiple half-open intervals through both profiles. Reject overlaps, wrong executed commands and fabricated teacher values.
- [ ] 2.2 Test eligibility for successful and failed recovery, delayed labels, missing rewards, timeout and held-out episodes. Assert no imitation windows cross invalid boundaries.
- [ ] 2.3 Run two DAgger aggregation rounds using original demonstrations and approved corrections. Save dataset lineage and compare each checkpoint to the frozen control on identical unassisted starts.

## 3. Evaluate reward learning separately

- [ ] 3.1 Align native transition rewards with human endpoint labels and preserve disagreements. If a classifier is enabled, report held-out false positives and false negatives before using it.
- [ ] 3.2 Compare supported HIL-SERL integration with the existing SAC path. Run a bounded simulated demo-plus-online update and verify executed actions, sampling proportions, timeout handling and checkpoint reload.
- [ ] 3.3 Report autonomous and assisted outcomes separately with attempt counts, intervention duration, recovery and success gain per human minute. Reconcile evidence with parent task 11.1 and identify missing human trials.
