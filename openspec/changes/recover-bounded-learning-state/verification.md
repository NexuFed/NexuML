# Private continuation at a supervised fit boundary

`fit_sample_checkpoint(..., previous=None)` starts a new learner. For
continuation, pass `previous=store.load(version)` with the new assigned base and
its exact `local_fit_manifest`. The learner restores the random streams and
starts a new bounded pass over the supplied view. It does not resume a live
iterator after a cap.

The fit returns the ordinary `LocalFitResult` and a separate `SampleCheckpoint`.
The checkpoint carries optimizer and scheduler state dictionaries plus
Torch CPU/device, Python, NumPy and sampler RNG state. Compatibility binds
the recipe, model contract, optimizer parameter order, source revision, split
metadata, device type and pipeline implementation. It permits a new authorized
view of the same split. A supplied additional objective also requires a trusted
identity for its implementation and fixed numerical settings. Changing that
identity rejects resume before the training stream opens; ordinary checkpoints
with no additional objective keep the same compatibility digest. `local_fit`
resets the optimizer and scheduler.

Use an owner-only directory with `NumericalCheckpointStore`. Stage the candidate
with `stage(checkpoint, expected_previous=version)`. Until
`promote(candidate, expected_previous=version)`, `load(version)` still reads
the predecessor and rejects the candidate. A rejected operation can
`discard(candidate)`; repeated discard and promotion of the same accepted
version are idempotent. Explicit first initialization uses
`expected_previous=None`. A selected version that is missing or corrupt fails
closed. The store uses JSON and Safetensors; no code or serialized trainer
checkpoint is loaded. Promotion only selects local learner state; it does
not approve or deploy a policy.

The current format replaces the ordered CPU Adam-specific format. Old
checkpoints remain on disk and are rejected explicitly on load; starting a
new learner is a separate choice.

Restart tests matched every output tensor and the complete private checkpoint
digest against an in-memory continuation from the same new base. CPU cases
covered ordered Adam/StepLR, shuffled AdamW/StepLR, and shuffled momentum
SGD/MultiStepLR with a three-step cap. CUDA covered shuffled AdamW/StepLR on an
RTX 4080 SUPER. The five-row views produced partial batches. Every continuation
started at half the original learning rate. Reset on the same base produced
different weights. An independent fit on a different view produced a different
history, and continuing left the original history unchanged. The two bounded
fit suites passed 119 tests.

Fault injection covered interrupted tensor write, interrupted pointer change
after keeping the complete candidate, cancel during fitting, mismatched
format/implementation, unexpected checkpoint tensors, and corrupt selected
bytes. None replaced the last valid selection. Critic, on-policy rollout and
SITE journal recovery require separate qualification.

The sample fit now restores its private RNG before the training loader starts
prefetching, and label-weighted draws use the operation's sampler generator.
A one-worker fit resumed with a different caller seed and reproduced the
first batch of a standalone loader initialized from the saved sampler state.
Repacked Adam checkpoints without moments or scheduler state were rejected
before training. The previous implementation failed all four focused cases;
the sample, interactive continuation and local fit CPU gate passed 122 checks
with three accelerator skips.

An independent review found that an explicit rate could disagree with an
optimizer history's configured rate. Both history policies previously
accepted `0.02` after a fit configured at `0.01` and silently used the
carried group rate of `0.005`. Both now reject the conflict before fitting,
without changing the history. Resubmitting with the original `0.01` retains
the current `0.005` group rate and advances the same AdamW counters from two
to four. Sample and local-fit CPU tests passed 141 checks with three skips;
lint, format and types passed.

The standalone sample receipt identifies the actual optimizer and scheduler
instances and the bounded precision setting alongside the effective
float32 matmul mode. This is diagnostic provenance; the fit still returns
the same numeric update and no private optimizer tensors.

## Private continuation at a PPO fit boundary

`fit_interactive_checkpoint(..., selection=InteractiveContinuation(...),
previous=...)` uses the ordinary bounded fit and the same numerical store.
Choose whether to retain critic weights, critic optimizer, actor optimizer,
and configured schedulers. Use `previous=None` to initialize a new private
learner, or `local_fit` for the reset baseline. `PPO.actor_scheduler` and
`PPO.critic_scheduler` are optional local factory specifications. They step
after each PPO minibatch update; selected schedulers include the associated
learning rates even if the corresponding optimizer moments reset.

Only the supplied actor is loaded as shared state. Continuation binds the
parameter order, installed implementation, scene contract, and learner
settings. It carries separate cumulative progress and local random streams.
Each bounded fit has a new collector, caller-supplied environment reset
seed and independent per-fit progress. No rollout or simulator state is
checkpointed.

On the deterministic CPU direct-collector fixture, the reset control and
both continuation profiles each consumed 16 new transitions and made eight
optimizer calls in the second FIT. Before collection the actor matched the
new assigned base, the critic and selected Adam moments matched the private
predecessor, and the unselected actor optimizer was empty. Both restarted
profiles matched every warm actor tensor at zero tolerance and reproduced
the exact private successor digest. The scheduler case advanced both
schedulers to step eight; resumed critic moments also reached step eight.
A second seeded learner had a different random stream without changing the
first learner's state or leaking state into caller randomness. The wider
bounded fit, supervised continuation, and reinforcement gate passed 153
checks; log: `/tmp/opencode/n255-private-numeric.4uzsFH/pytest.log`.
An installed SO-101 control then ran two successful 2,560-transition FITs
in separate Isaac processes on one RTX 4080 SUPER. The second process
loaded a deliberately rebased actor byte for byte before collection, with
both Adam moment counters already at step 20 and the retained CUDA random
stream. The new FIT counted another 40 optimizer calls; both schedulers
reached step 40. The private checkpoint counted 5,120 transitions, two
batches, and 40 minibatch updates. Peak Torch reserved memory was 30 MiB
in both processes. This tests restart and actor rebasing on Isaac; the
zero-tolerance comparison was on CPU. Receipts:
`/tmp/opencode/n255-isaac-private.SBGOLN/result/`.

A subsequent regression injected global reseeding into environment
construction and explicit reset, and removed a selected optimizer's Adam
slots. Simulator initialization no longer overwrites learner RNG; missing
or incompatible slots fail before a collector opens. All 153 CPU tests in
the wider gate still pass (`/tmp/opencode/n255-private-rng.dLgRUX/pytest.log`).
SITE custody needs separate evidence.
## Recovery and export review

The sample and interactive checkpoints record the exact optimizer slots
that were initialized. Removing one complete slot and its tensor bytes is
rejected before optimizer restore, while a legitimately untouched parameter
can still have no slot. Fresh-process continuation tests reproduce the
warm successors and scheduler state.

Sample fitting and held-out evaluation compare incoming immutable buffers
to the installed pipeline. Held-out sample evaluation also retains the
existing visualization suppression when building the runtime. Offline
policy restoration shares policy assembly with training without importing
Lightning into inference packages. The recovery, categorical and grouped
inference, and LeRobot regression selection passed 310 tests with three
skipped hardware cases.

Bounded episode FIT uses training rows for runtime shape and input-contract
probes as well as for sampling. A dataset with validation rows first
reproduced a held-out tensor read in the previous wheel. The corrected
wheel and source each passed 273 checks with three skips, including a
fixture that raises on any held-out tensor access during FIT. Standalone
training and independent evaluation retain their own dataset setup.
