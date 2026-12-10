# Bounded sample verification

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
