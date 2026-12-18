# Bounded sample verification

## Compatible Ray collector and CI profiles

The collector no longer compares the TorchRL release to an exact version.
The installed public collector still kills workers on shutdown. Its default
weight transport also starts a rendezvous actor. NexuML keeps the close
acknowledgment, bounded policy publication and stale-rollout barrier around
the upstream collector so an owned simulator can close before its actor exits.

Real Ray tests ran on TorchRL `0.15.0`, Torch `2.11.0+cu130`, and Ray `2.58.1`.
They checked acknowledged publication vs. worker policy tensors, rollout
freshness, cancellation and simulator close, unavailable and partial
placement, clean resumption, a CUDA learner with CPU workers, and preserving
borrowed Ray runtimes. The mixed test selection passed 151 tests with one
skip; the separate CUDA/continuation selection passed three with three
simulator-profile skips.

CI's portable test matrix resolves `rl-worker` from package metadata. The
Isaac image preflight follows the image's resolver and keeps `docopt` as its
source-build exception. A fresh dry run resolved 342 packages without
reading the workspace lock. Packaging, media diagnostics and bounded fits
passed locally. This is not a shared-image build or managed simulator run.

Bounded sample training reinitializes the declared process RNG after runtime
construction and shape checks. The independent sampler stream and private
continuation restore retain their existing roles.

Bounded initialization seeds the CPU and only the selected CUDA device. The
previous installed episode path called Lightning's process-wide seed helper
even for a CPU fit, which reached the operation to reseed all CUDA devices.
The regression rejects that call and still checks training-only reads and
restoration of Python, NumPy and CPU Torch RNG state. The local-fit and
interactive continuation selection passed 97 tests in source and installed
wheels, with the CUDA-only case skipped in each CPU selection.

An installed layer can declare persistent numeric buffers immutable for
bounded samples using `PipelineLayer.sample_immutable_buffers`. The fit
verifies their installed values at admission and rejects a completed fit if
it changes one. Undeclared buffers still fail before optimization. A
buffered-layer fixture used its declared calibration in training, preserved
the exact value and rejected a deliberate mutation. The sample, local-fit
and export tests passed 141 tests with one skip.

For sample pipelines, `PipelineLayer.sample_mutable_buffers` explicitly
declares which persistent buffers are `local` and which are `returned`.
The shared snapshot must carry the installed initial value for a local
buffer. Its learned value is restored only from the private checkpoint;
evaluation starts from the approved shared snapshot. A returned buffer
must be floating point, starts from the caller's supplied tensor and is
included in the numeric result. A changing integer counter and floating
training scale exercised both policies, a new assigned scale, a denied
private-counter override and independent evaluation. Separate shuffled
AdamW controls matched two uninterrupted epochs against two one-epoch
segments exactly, including weights, private slots, scheduler and RNG
tensors. The follow-up rejects an altered private shape or dtype before
returning a successor. It also checks denied declarations and observes the
actual local and returned values during isolated evaluation. The standalone
sample and local-fit gate passed 133 tests with three skips. Prepared
workers use the same validated layer declarations to retain the installed
shared value for private buffers and return explicitly declared numeric
buffers. Their reset-mode matched fit is documented in NexuFL's native
backend verification; prepared fits do not restore these private buffers.

## Numerical snapshot and objective migration

The schema-4 manifest checks the exact tensor digest, roles, processor and
ordered routing. The caller retains any external identity. A trusted local
objective receives the live authorized trainables on their training device;
the numeric request and checkpoint contain no callable. Primary, auxiliary
and total losses retain separate metrics. The analytic CPU test uses two SGD
updates with an independent reference, checks frozen parameters and rejects
invalid or disconnected contributions.

Local-fit, sample-fit and Isaac Lab contract suites: 111 passed, 76 skipped.
Standalone training suites: 20 passed, 2 skipped. The focused objective suite
passed all eight tests, including the numerical gradient reference on CUDA.
The native simulator skips do not establish Isaac platform qualification.

The bounded `local_fit` entry now owns the fit lifecycle directly. Its
sample-fit tests cover independent sampler seed, two shuffled epochs,
partial batches, explicit batch size and learning rate, and the same
fresh-process continuation check. The bounded sample and local-fit
suites passed 114 tests. The training loss for a bounded sample fit is
the mean over its completed batches.

Bounded sample fitting and inference use the highest float32 matrix
multiplication precision and restore the caller's setting on return or
interruption. The fit receipt records the effective setting. A standalone
`NexuSession.test()` still uses the caller's setting. The sample and local-fit
suites passed 115 tests in the standalone NexuML environment.

Dry-run resolution succeeded for both published training Docker profiles
(CUDA 12.8 and 13.2) and the Isaac overlay (CUDA 13.0). The Dockerfiles
resolve from compatible declarations and record installed inventories.
The host had insufficient free disk for a clean image rebuild; the
resolver checks and 16 packaging tests do not establish image/device
qualification.

Fresh core and bundled-library wheels built from `da516969` passed
dependency checks in an isolated CPython 3.12 `cu128` environment.
The installed bounded episode fit passed with server and simulator imports
blocked. All 32 sample-view tests passed against those same wheels, including
fresh-process checkpoint continuation with an independently assigned base.
The checkout's local-fit, sample-fit and device-reporting gate passed 123
tests on the existing CUDA 13.0 development profile. Receipts:
`/tmp/opencode/n255-nexuml-wheel-fit.IscTc8/`.

## Bounded episode isolation and reset-mode RNG

The bounded episode fitter reads and fingerprints only training tensors.
It still checks the split and clock metadata, and the same session runs
the optimizer without a validation loop or checkpoint export. A fixture
with training, validation and test episodes throws on any held-out row
read; the bounded fit completes all 12 requested windows anyway.

The operation restores caller Python, NumPy and Torch RNG after a bounded
episode fit and after reset-mode PPO. The PPO regression also checks RNG
and resource cleanup on injected setup, step and close failures. All
five checks failed on `2367d4e7`. Bounded episode, sample, interactive and
LeRobot suites passed 230 tests with three skips from source and again
from the installed wheel with checkout imports disabled.

## Earlier sample-view results

The NexuLibrary CIFAR-10 GroupNorm ResNet-18 reference read official local data,
with seed 42 for both CPU fits. The first train view `(83, 91)` performed one
optimizer update over two examples. Its resulting weights `83ec4fcf…` were the
input to the second fit on `(12, 4, 223)`, which performed one update over three
examples and returned `3bd30992…`. Both fit calls changed the supplied model
state. The held-out test view `(10, 20, 33)` evaluated the second snapshot with
loss 5.01410675. These small views test execution, not accuracy or parity.

The focused CPU regression run passed 151 tests with 6 skips. It included
ordinary standalone supervised training, episode/actor handoffs, policy
evaluation, assignment ordering, exact budgets, independent snapshot evaluation
and exception/interrupt cleanup. The how-to example also ran on the CIFAR
reference using the same public APIs.
## Installed source and state boundary recheck

At `86ff005e`, pipeline state is read once for common snapshot validation,
and bounded sample fitting applies trainable scope once. The repeated-scope
regression failed on the parent wheel and passed on the replacement. The
baseline and candidate installed CPU gates each passed 280 tests with ten
CUDA cases deselected and NexuFL imports blocked. The candidate source
gate passed the same selection.

A separate installed CPU selection passed 301 tests with two skips and
one GPU case deselected, covering sample and local fit, source composition,
LeRobot, interactive continuation, environment scope and offline training.
The sample cases exercise immutable, locally retained and explicitly
returned buffers, including invalid mutation before publication.

An external wheel registered a deterministic generator with fixed
train/validation/test row metadata using `DataSourceDefinition` and
`NexuDataset`. The installed `local_fit` API consumed ordered positions
`(7, 2, 4, 1, 3)` in each of two epochs: ten visits and four optimizer
steps with a changed tensor snapshot. A wrong revision failed before a
row was generated. The generic `synthetic` source has no split metadata
and still rejects a bounded split view.

The installed `ExportedDataset` reader then loaded the same 13-row
finite source before and after relocation. Ordered features and labels
matched, and the same five selected rows produced identical metrics
and updated tensor digest (`21e50193208c…`) in two steps. The original
root was removed before the relocated fit. An invalid source revision
was rejected before reading a sample. Both source cases used fresh
NexuML and bundled Library wheels with no federation package installed.

The final generic CUDA 12.8 and 13.2 dependency dry runs each resolved
237 packages on CPython 3.13. The CUDA 13.0 Isaac Dockerfile path
resolved 339 on CPython 3.12 using the declared package index for its
converter. The generic path disables development sources; the robotics
path retains that package index. Both Dockerfiles record installed
inventories and do not consume the workspace lock. These resolver checks
are separate from the wheel import checks and the installed Isaac
reference on the existing compatible image.

Fresh learner wheels passed 366 installed tests across Isaac process
and runtime, independent policy CLI, policy evaluation CLI, scene
sampling and environment job scope on CPython 3.12.16 with Torch
`2.11.0+cu130`, CUDA hidden and no federation package installed. See the
[episode snapshot](../support-weighted-episode-views/verification.md#installed-so-101-push-snapshot-and-mixed-view-regression),
[supplied lane plan](../support-weighted-environment-fits/verification.md#installed-20-lane-snapshot-boundary)
and [private-state checks](../recover-bounded-learning-state/verification.md)
for capped work, seed/snapshot behavior, independent reload and resource
release. The consuming NexuFL client runs on the same public numerical
boundary; the separate `rg/clean_robotics` worktree was not used.
