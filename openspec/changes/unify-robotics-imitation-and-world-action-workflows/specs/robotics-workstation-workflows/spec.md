## ADDED Requirements

### Requirement: One executable SO-101 walkthrough
The workstation guide SHALL collect one mixed LeRobot dataset and present alternative training sections followed by a common continuation, export, evaluation and playback sequence.

#### Scenario: Choose any one supervised recipe
- **WHEN** an operator selects SmolVLA, LaWAM, NexuWAM or ACT with red-to-yellow, red-to-purple, red-on-blue, push and region
- **THEN** the recipe SHALL accept data_path, tasks, windows, balance, seed, sampling_seed, microbatch, stride, checkpoint_steps, max_steps and max_epochs
- **AND** only the training block and its run directory SHALL change between models. No external conversion, model wrapper or recollection SHALL be required.

#### Scenario: Inspect a resolved run
- **WHEN** the selected recipe resolves its training inputs
- **THEN** it SHALL report dataset version, per-task split and success counts, independent families, eligible windows, sampling mass, trainable components, schedule, batch and accumulation, limits, control rate, horizon and stride before training
- **AND** it SHALL distinguish estimated dataset passes from actual draws, valid targets, optimizer updates and observed learning rates.

### Requirement: Cumulative budgets and durable intermediate checkpoints
Single-phase supervised recipes SHALL retain initial checkpoint requests and schedule settings when continuing a named run with larger cumulative training limits.

#### Scenario: Continue the documented short fit
- **WHEN** a run initialized with 100 steps and 500 epochs resumes with a 20000-step limit and 500 epochs
- **THEN** continuation SHALL restore model, optimizer, scheduler, sampler progress and the original dataset version without restarting warmup or repeating published steps
- **AND** training SHALL stop at the first cumulative limit reached and preserve the original requested intermediate checkpoint list.

#### Scenario: Storage cannot publish or restore a checkpoint
- **WHEN** required publication primitives are unavailable or the selected checkpoint is incomplete, stale or inconsistent with recorded progress
- **THEN** the workflow SHALL report an actionable error before relying on that artifact, preserve the last verified checkpoint and never treat the broken artifact as exportable.

#### Scenario: Preserve staged training
- **WHEN** an existing multi-phase world-action plan is interrupted
- **THEN** its saved phase plan SHALL resume under existing phase-specific rules without treating the single-phase limit override example as a supported phase override.
