# Tasks

## 1. Private checkpoint boundary

- [x] 1.1 Declare complete serializable private roles for the first supported learner; test refusal of unqualified learners and incompatible algorithm, parameter mapping, objective or private-state version.
- [x] 1.2 Stage and verify private successor data separately from its committed predecessor. Interrupt writes, selection and repeated promotion/discard; verify partial output cannot replace the last valid version.
- [x] 1.3 Restore private optimizer/scheduler, counters and RNG while importing shared tensors from the explicitly assigned base; verify an older checkpoint cannot overwrite that base or leak private fields in the result.

## 2. Recovery proof

- [x] 2.1 Compare the next deterministic update after a fresh-process restore with a warm continuation using the same new base and data order. Record exact counters, learning rate, tensors and declared tolerances.
- [x] 2.2 Document and test reset, supported continuation, missing/corrupt state and canceled-fit outcomes. Qualify critic/replay separately if advertised and demonstrate stale on-policy data is discarded.

## 3. Continuation for reusable local training

- [x] 3.1 Remove any dependency on federation versions or identifiers from the checkpoint boundary. Verify explicit reset and warm/restarted AdamW continuation alongside the existing Adam profile. Test new initial tensors, separate local histories, compatible authorized view changes, incompatible settings, cancellation and discarded successors. Keep caller-controlled state selection and no external orchestration.
- [x] 3.2 Extend the boundary to bounded PPO. Compare reset, private critic with critic optimizer, and private critic with both optimizers. Prove a new assigned actor, no prior rollouts, compatible parameter order, private randomness, scheduler progression, exact budgets, and warm versus fresh-process equivalence on a deterministic CPU environment.
