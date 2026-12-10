# Private continuation at a supervised fit boundary

The `ordered-cpu-adam-steplr-v1` profile supports full epochs on one fixed
ordered `SampleView`, CPU float32, single-process loading, native Adam and
epoch-stepped StepLR. `fit_sample_checkpoint(..., previous=None)` explicitly
starts a new learner. For continuation, pass `previous=store.load(version)`
along with the new shared base and its exact `local_fit_manifest`.

The fit returns the ordinary `LocalFitResult` and a separate `SampleCheckpoint`.
The checkpoint carries named Adam moments and step counters, scheduler epoch
and rate, and Torch/Python/NumPy RNG state. Compatibility binds the installed
recipe, model contract, parameter scope, sample order and metadata identity,
and pipeline implementation. Shared tensors are imported solely from the
new handoff. The ordinary `local_fit` entry still resets the optimizer.

Use an owner-only directory with `SampleCheckpointStore`. Stage the candidate
with `stage(checkpoint, expected_previous=version)`. Until
`promote(candidate, expected_previous=version)`, `load(version)` still reads
the predecessor and rejects the candidate. A rejected operation can
`discard(candidate)`; repeated discard and promotion of the same accepted
version are idempotent. Explicit first initialization uses
`expected_previous=None`. A selected version that is missing or corrupt fails
closed. The store uses JSON and Safetensors; no code or serialized trainer
checkpoint is loaded. Promotion only selects local learner state; it does
not approve or deploy a policy.

In the restart test, the next fit used a different shared base and the same
ordered five-row view. The warm and fresh-process successors matched every
shared tensor exactly and staged the same private content identity. The
learner advanced from one epoch and two updates to two epochs and four updates,
at half the previous learning rate. The fresh reset path on that same base
produced a different update.

Fault injection covered interrupted tensor write, interrupted pointer change
after keeping the complete candidate, cancel during fitting, mismatched
profile/implementation/slot shape, and corrupt selected bytes. None replaced
the last valid selection. The supported profile is supervised; no critic,
on-policy rollout, accelerator or SITE journal recovery is claimed.
