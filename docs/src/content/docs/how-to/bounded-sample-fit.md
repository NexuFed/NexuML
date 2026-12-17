---
title: Fit an assigned dataset view
description: Fit an exact model snapshot on authorized split-relative sample positions.
---

Use the same installed `ScenarioSpec` for standalone training and bounded fits. For
bounded fits, choose a supervised recipe with fixed `train` and held-out splits,
declared model inputs and one device. The native Torch loader keeps its transforms,
batch size, shuffle and sampling rules. Workers, when used, must be nonpersistent.

Run this example with a locally installed scenario file and pinned dataset revision:
`python fit_view.py path/to/scenario.py dataset-v1`. The recipe must have at least
three training rows and two test rows.

```python
import sys

from nexuml.core.compiler import compile
from nexuml.core.scenario_loader import load_scenario_file
from nexuml.training import SampleScope, SampleView, evaluate_view, local_fit, local_fit_manifest

recipe = load_scenario_file(sys.argv[1]).scenario
revision = sys.argv[2]
base = compile(recipe).state_dict()

# The operator sets these permissions from the installed dataset, not the request.
train_scope = SampleScope(revision, "train", frozenset({0, 1, 2}))
test_scope = SampleScope(revision, "test", frozenset({0, 1}))
train_view = SampleView(revision, "train", (2, 0, 1))
test_view = SampleView(revision, "test", (0, 1))

result = local_fit(
    trusted_recipe=recipe,
    initial_tensors=base,
    model_manifest=local_fit_manifest(recipe, base, sample_scope=train_scope),
    sample_view=train_view,
    sample_scope=train_scope,
    budget={"epochs": 1},
    seed=42,
)

report = evaluate_view(
    recipe,
    result.updated_tensors,
    test_view,
    model_manifest=local_fit_manifest(recipe, result.updated_tensors, sample_scope=test_scope),
    sample_scope=test_scope,
    seed=17,
)
print(result.metrics)
print(report.metrics)
```

Positions are zero-based within the named split. Each fit imports the supplied
state and resets optimizer and scheduler. Use `{"steps": n}` for an exact update
count or add `steps` to an epoch budget as a cap. Eligible samples count distinct
assigned positions. Actual visits include repeats and the last partial batch.
The receipt records learning-rate changes and the stop reason.
Pass `batch_size` or `learning_rate` to override the installed defaults.
`sampler_seed` controls shuffle independently from the operation seed. The report
records effective batch size, shuffle, overrides and batch-mean training loss.

For segmented fits that should carry only optimizer moments, create a
`SampleOptimizerHistory()` and pass it as `sample_optimizer` on each call.
Each successful call updates that history. The caller still supplies the model
snapshot and seeds, and each call creates its scheduler afresh. For `StepLR`,
`MultiStepLR`, and `ConstantLR`, `SampleOptimizerHistory(keep_scheduler=True)`
also carries the epoch position. For full private continuation, including
the RNG streams, use
`fit_sample_checkpoint` instead.

The recipe keeps its fit-start and train-epoch hooks. Validation, standalone
finalization, checkpointing and exports do not run inside a bounded fit.
Recipes with callbacks, validation-driven schedulers, post-training mutation or
unqualified model buffers are rejected. Evaluation uses the recipe's test metrics
and an explicitly authorized validation or test view; it does not construct an
optimizer. Use one explicit device and keep unrelated training in a separate
process when it also changes process-wide RNG or trainer settings.
