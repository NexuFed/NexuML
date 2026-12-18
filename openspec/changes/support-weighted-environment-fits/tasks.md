# Tasks

## 1. Task-aware direct collection

- [x] 1.1 Bind authorized task and goal variants to the exact actor/processor before environment creation. Test wrong action units, unauthorized task, zero mass and unsupported execution placement.
- [x] 1.2 Add deterministic reset- versus transition-unit scheduling at the native collector boundary. Use unequal-duration tasks to verify separate denominators, whole-rollout feasibility, stable allocation and explicit shortfalls.
- [x] 1.3 Validate whole-rollout transition limits; for any supported episode-count budget test vectorized completion and trailing-batch semantics. Reject unqualified combinations without consuming frames.

## 2. Update, evaluation and release

- [x] 2.1 Import and synchronize the supplied actor before direct collection, then use the existing PPO update. Start a second fit from another base and verify no stale rollout, optimizer or critic crosses the reset boundary.
- [x] 2.2 Compare observed fresh transitions, completed episodes, rollout batches and optimizer steps to receipts. Verify fresh-environment evaluation returns task metrics without advancing the training RNG or collector.
- [x] 2.3 Cancel/fail during setup, rollout and close; verify collector processes, simulator and device resources are released. Publish the bounded direct invocation and demonstrate a real Library Isaac fit/evaluation before claiming that target.

## 3. Requalify the shared local interface

- [x] 3.1 Migrate actor calls to the generic numeric snapshot boundary. Exercise two different bases without any global version argument or federation package and check independent reload and evaluation.
- [x] 3.2 Accept a resolved lane allocation alongside standalone sampling. Verify 20 lanes with 16/2/2 and each rotation using the same API. Reject malformed or infeasible exact requests before collection. Cover rounded, zero-slot, reset and unequal-duration cases. Validate the supplied allocation against the local geometry and realize it once without a second scheduling decision. Report measured counts. Use existing checks for unaffected cases.
