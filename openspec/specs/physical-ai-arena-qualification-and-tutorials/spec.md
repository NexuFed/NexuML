# physical-ai-arena-qualification-and-tutorials Specification

## Purpose

Make Physical AI learning outcomes independently reproducible and connect operator walkthroughs to the evidence required by the [D9 qualification protocol](../../changes/archive/2026-12-22-add-episodic-physical-ai-learning-workflows/design.md#d9-what-counts-as-a-working-scenario).

## Requirements

### Requirement: Reproducible outcome evidence
Each required task and model assignment SHALL have a runnable scenario and documented inputs, train, resume, export, independent evaluation and separate playback commands in the shared runtime. Qualification SHALL use design D9's predeclared per-seed floors, disjoint suites, native outcomes and immutable artifact identities.

#### Scenario: An operator reproduces a result
- **WHEN** the operator reloads the package in a fresh process without training data or teacher assistance
- **THEN** the complete benchmark, confirmation and perturbation results identify the evaluated weights, starts, uncertainty, costs and failures; a separate development playback demonstrates the behavior without changing scoring.

#### Scenario: A favorable average hides a failure
- **WHEN** any required seed or variant misses its floor or a suite is incomplete
- **THEN** report that result separately and keep the affected outcome open regardless of the aggregate score.

### Requirement: Arena is the primary closed-loop manipulation benchmark
Official compatible SO-101 and G1 manipulation benchmarks SHALL use the native Arena runner and recorder through the independent evaluator. RL, imitation, VLA and WAM policies SHALL share conditions, task predicates and budgets when their observation and action contracts permit. NexuLibrary owns task configuration, difficulty, success and diagnostics; NexuML owns execution and reporting.

#### Scenario: Arena is the primary closed-loop manipulation benchmark is exercised
- **WHEN** A policy trained offline is evaluated from its complete exported package
- **THEN** a fresh Isaac/Arena environment runs actual closed-loop actions and native success is reported separately from reward and offline losses; no training session is created for scoring.
- **AND** playback, data collection and diagnostic interventions cannot substitute for official scoring.

#### Scenario: An Isaac task has no compatible Arena benchmark
- **WHEN** the official task is locomotion or motion tracking and Arena is unsupported
- **THEN** the independent evaluator uses the native Isaac Lab metrics and records the actual environment identity.

### Requirement: Durable evaluation tracking and lineage
Existing logging SHALL persist the completed evaluation report, condition definitions, native episode records, failure traces and requested supported media before temporary storage is removed. NexuLibrary robotics scenarios SHALL default to MLflow and support local logging alternatives.

#### Scenario: An Arena push evaluation is compared after its temporary outputs are removed
- **WHEN** a packaged policy is evaluated with MLflow tracking
- **THEN** the tracking run retains seeds and initial poses, goal geometry, outcomes, task-specific progress and failure traces, and artifact identifiers sufficient to compare success by distance and failure stage without another rollout.
- **AND** the training run ID, checkpoint digest and evaluated package or policy hashes are queryable when present; optional media identifies its recorded condition and does not change the episode budget.
- **AND** the evaluation wall time includes native environment setup, rollout and environment cleanup, with rollout time reported separately.

### Requirement: Evaluation results and feedback remain separate
Evaluation SHALL report actual success, collisions/constraints where supported, completion time, fall/tracking metrics, future-observation errors and horizon degradation for WAMs, plus latency tails/control rate and resource usage. Optional rollout recording SHALL preserve native outcomes through the existing dataset path. Frozen held-out benchmarks SHALL not be admitted into training automatically.

#### Scenario: Evaluation results and feedback remain separate is exercised
- **WHEN** An evaluation reveals failed episodes and a subsequent collection run records similar failures
- **THEN** only explicitly authorized collection data enters a new version, and benchmark identities and original results remain unchanged.

### Requirement: Local and Ray qualification with upstream comparison
Every required reference SHALL have documented local commands and appropriate Ray Jobs qualification using existing profiles, GPU placement and headless/visualized modes. Record updates, resume, clean export/reload, held-out native outcomes and equivalent upstream comparisons. Label smoke tests, mocks, pretrained-only runs and scripted successes distinctly. Resource-gated items SHALL remain open until verified; rental or large downloads require approval.

#### Scenario: Local and Ray qualification with upstream comparison is exercised
- **WHEN** A reference trains locally and a Ray smoke/learning run uses the same scenario
- **THEN** logs record versions, seed, budget, updates, task outcomes, resources and artifact identity, without redundant CPU copies or requiring visualization to train.

### Requirement: Tutorials and no regression
NexuMLTutorial rg/robotics SHALL document component authoring and the simulation-to-learning workflow with public components. NexuML and NexuLibrary SHALL retain typed discovery, documented scenario conventions, optional dependencies and classical/supervised regression coverage.

#### Scenario: Tutorials and no regression is exercised
- **WHEN** A clean user follows the tutorial on a supported runtime and runs an existing non-robotics scenario
- **AND** the tutorial covers simulated data, LeRobot/Lance export and reading, temporal windows, offline fitting without starting the simulator, independent evaluation and local/Ray execution in the common environment
- **THEN** the documented path works without private library or physical robot, and generic functionality remains intact.

### Requirement: Standalone scoped acceptance and traceability
This change SHALL own its revised delivery checklist, exact layout and quality gates and specify exact baseline and related requirements without modifying or duplicating existing implementation machinery. Existing roadmap/archived evidence SHALL remain intact; reuse only revision-compatible receipts and do not close unrelated gates. No NexuFL changes, automatic deployment or physical actuation are required.

#### Scenario: Standalone scoped acceptance and traceability is exercised
- **WHEN** The proposal is implemented and reviewed
- **THEN** a revision-bound matrix maps each requirement to tests, commands and evidence or explicit resource/device blocker, while original proposals and unrelated gates remain unchanged.

### Requirement: Qualification uses the unified lock
All required native learning, data and evaluation evidence SHALL identify the accepted common uv.lock and shared runtime. Local and Ray execution SHALL use the same compatible dependency set, with no external model server or separate virtual environment. Historical results SHALL remain attributable and be requalified where affected by the new lock. Existing GR00T N1.7 results remain historical comparison evidence.

#### Scenario: A WAM checkpoint is trained and evaluated
- **WHEN** The user runs offline training and subsequently scores the policy in Isaac Lab-Arena
- **THEN** both runs use same installed dependency environment with documented separate job lifecycles, actual resume/export and held-out task results, and any dependency or resource blocker remains visible rather than hidden by another runtime.

### Requirement: Common task progress and benchmark robustness
Independent evaluation SHALL freeze conditions, budgets and thresholds before scoring, investigate installed Arena support for parallel evaluation before adding execution machinery, and use existing Ray placement for independent jobs when needed. It SHALL retain per-condition resets and paired prompts when batching or sharding, and report native success separately from reward and offline loss. Execution alone SHALL NOT qualify a failed policy.

#### Scenario: Two policy families share a manipulation task
- **WHEN** They are scored on the same frozen physical conditions
- **THEN** task outcomes/milestones and raw per-condition results are comparable, differences in observations, control rates, architecture and training budget are disclosed, and benchmark data never enter later learning.
- **AND** report reach, grasp, lift, transport, release/settled placement and failure stage where relevant, uncertainty, physical/visual robustness, recovery, instruction generalization, timing and resource metrics.

#### Scenario: A WAM forecasts a benchmark trajectory
- **WHEN** the evaluator scores future predictions
- **THEN** compare predictions against aligned actual futures and stationary and action-agnostic controls.

### Requirement: Distinct train, play, evaluate and optional viewing
NexuML SHALL preserve train (weight updates), play (fixed-policy inspection without scoring), evaluate (independent official metrics) and recording through existing interfaces. Scenarios SHALL default to headless with explicit runtime opt-in for existing Viser/native viewers. Offline fitting SHALL NOT start Isaac.

#### Scenario: A user toggles visualization on the same scenario
- **WHEN** The user trains with or without watch, plays a fixed package, or evaluates the same compatible policy with or without an explicitly selected viewer
- **THEN** headless runs open no listener, viewed runs show actual changing simulation state, read-only spectator does not change policy/physics/seeded outcomes, private access/cleanup/reconnect work, and unsupported provider/viewer combinations fail explicitly.
- **AND** supported online training, playback, evaluation and collection use common controls and safe private transport. Arena scores package weights with the native runner, never playback.

#### Scenario: Offline learning is visualized through snapshots
- **WHEN** An ACT, VLA or WAM trainer reaches a configured snapshot interval
- **THEN** evaluation/playback consumes an immutable exported policy in an independently scheduled bounded job without creating a second learner or launching Isaac inside the offline fit process; optional WAM diagnostics align input/predicted/actual future observations and actions without modifying results.

### Requirement: Operator handoff from training to a verified result
The supported robotics workflows SHALL provide a reproducible path from a clean installation through training, resume, export, visual inspection and independent scoring. An operator SHALL be able to identify the package, its compatible scenario, the selected evaluation and the resulting records without private knowledge of the training session.

#### Scenario: An operator uses the saved package
- **WHEN** a colleague follows the quickstart on a remote GPU and opens the private browser viewer from a laptop
- **THEN** the operator can observe several complete development episodes at human speed, stop playback, independently score the same package and locate its run and native results after worker shutdown.
- **AND** the guide states which inputs and permissions are required, how to forward the worker port and which playback starts differ from training or scoring.

#### Scenario: Training exported a policy with evaluation disabled
- **WHEN** the embedded evaluation budget is zero
- **THEN** the handoff identifies the compatible evaluation input or explains what is missing, and a zero-episode operation is clearly reported as skipped or rejected with actionable guidance.
- **AND** training can continue to disable automatic evaluation, and running playback cannot produce a benchmark pass.

#### Scenario: The software is reviewed while learning targets remain open
- **WHEN** the maintained workflow matrix, clean installs, regression checks, headless and watched execution, artifact recovery and independent walkthrough have evidence
- **THEN** reviewers can make a software merge decision separately from the required learned outcomes. Missing evidence, failed scores and conditional features stay visible with their actual status.

#### Scenario: An operator switches from online PPO to offline ACT
- **WHEN** the operator launches the two recipes through the same CLI from the same directory into named run directories
- **THEN** both runs report what they will use and where outputs will go; ACT takes the converted dataset path while joint PPO requires none.
- **AND** the completion output identifies the actual checkpoint, exported policy and tracking locations and gives copyable resume, paced play and independent score commands using the compatible task and evaluation recipe.
- **AND** this handoff extends to all eight maintained workflows with their declared inputs and export adapters; it does not claim that a smoke fit meets learned-quality thresholds or that an experimental stage supports autonomous playback.
