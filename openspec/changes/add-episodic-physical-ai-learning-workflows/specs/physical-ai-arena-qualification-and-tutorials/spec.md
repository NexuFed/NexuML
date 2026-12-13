# Independent evaluation, execution and documentation

## ADDED Requirements

### Requirement: Arena is the primary closed-loop manipulation benchmark
The existing independent evaluator and Arena adapter SHALL score compatible RL, IL, VLA and WAM policies for SO-101 manipulation and G1 loco-manipulation in Isaac Lab-Arena. Preserve native success, episode resets, held-out seeds and goals, metrics and optional media. For locomotion and motion tracking, the same evaluator SHALL use native Isaac Lab metrics and use Arena only where supported.

#### Scenario: Arena is the primary closed-loop manipulation benchmark is exercised
- **WHEN** A policy trained offline is evaluated from its complete exported package
- **THEN** a fresh Isaac/Arena environment runs actual closed-loop actions and native success is reported separately from reward and offline losses; no training session is created for scoring.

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
Independent evaluation SHALL report native reach, grasp, lift, transport, release/settled placement and failure stage where relevant, task success separately from reward and offline loss, uncertainty, physical/visual robustness, recovery, instruction generalization, timing and resource metrics. WAM forecasts SHALL compare aligned actual futures to predicted futures and stationary/action-agnostic controls. Conditions, budgets and thresholds SHALL be frozen before evaluation; a failed policy is not qualified merely because it ran. Use maintained Arena parallel evaluation where supported and existing Ray otherwise.

#### Scenario: Two policy families share a manipulation task
- **WHEN** They are scored on the same frozen physical conditions
- **THEN** task outcomes/milestones and raw per-condition results are comparable, differences in observations, control rates, architecture and training budget are disclosed, and benchmark data never enter later learning.

### Requirement: Distinct train, play, evaluate and optional viewing
NexuML SHALL preserve train (weight updates), play (fixed-policy visual inspection, no benchmark score), evaluate (independent official metrics), and recording through existing interfaces. A scenario SHALL be headless by default; viewing SHALL be explicitly opt-in at execution time using existing Viser/native viewers, safe private transport and common controls across supported online training, playback, evaluation and collection. Arena evaluation SHALL keep native runner and package weights, not substitute playback for scoring. Offline fitting SHALL not start Isaac; optional immutable snapshot playback/evaluation SHALL use an independent process or Ray placement in the same dependency environment.

#### Scenario: A user toggles visualization on the same scenario
- **WHEN** The user trains with or without watch, plays a fixed package, or evaluates the same compatible policy with or without an explicitly selected viewer
- **THEN** headless runs open no listener, viewed runs show actual changing simulation state, read-only spectator does not change policy/physics/seeded outcomes, private access/cleanup/reconnect work, and unsupported provider/viewer combinations fail explicitly.

#### Scenario: Offline learning is visualized through snapshots
- **WHEN** An ACT, VLA or WAM trainer reaches a configured snapshot interval
- **THEN** evaluation/playback consumes an immutable exported policy in an independently scheduled bounded job without creating a second learner or launching Isaac inside the offline fit process; optional WAM diagnostics align input/predicted/actual future observations and actions without modifying results.
