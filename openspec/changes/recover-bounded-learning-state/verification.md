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
view of the same split. `local_fit` resets the optimizer and scheduler.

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
