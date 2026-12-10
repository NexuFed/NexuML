# Tasks

## 1. Private checkpoint boundary

- [x] 1.1 Declare complete serializable private roles for the first supported learner; test refusal of unqualified learners and incompatible algorithm, parameter mapping, objective or private-state version.
- [x] 1.2 Stage and verify private successor data separately from its committed predecessor. Interrupt writes, selection and repeated promotion/discard; verify partial output cannot replace the last valid version.
- [x] 1.3 Restore private optimizer/scheduler, counters and RNG while importing shared tensors from the explicitly assigned base; verify an older checkpoint cannot overwrite that base or leak private fields in the result.

## 2. Recovery proof

- [x] 2.1 Compare the next deterministic update after a fresh-process restore with a warm continuation using the same new base and data order. Record exact counters, learning rate, tensors and declared tolerances.
- [x] 2.2 Document and test reset, supported continuation, missing/corrupt state and canceled-fit outcomes. Qualify critic/replay separately if advertised and demonstrate stale on-policy data is discarded.
