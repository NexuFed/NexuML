# Bounded sample verification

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
