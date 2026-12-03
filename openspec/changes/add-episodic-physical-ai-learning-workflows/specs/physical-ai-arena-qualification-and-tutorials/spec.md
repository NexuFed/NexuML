# Independent evaluation, execution and documentation

## ADDED Requirements

### Requirement: Arena is the primary closed-loop manipulation benchmark
Reuse existing evaluation.policy and Arena adapter; Isaac Lab-Arena SHALL be the canonical independent closed-loop evaluator for SO-101 manipulation and G1 loco-manipulation across compatible RL, IL, VLA and WAM policies. Preserve native success criteria and episode resets, held-out seeds/goals, optional media and metrics; locomotion/motion tracking SHALL use the native Isaac Lab metrics through the same independent evaluator, integrating Arena where supported rather than fabricating nonexistent Arena tasks.

#### Scenario: Arena is the primary closed-loop manipulation benchmark is exercised
- **WHEN** A policy trained offline is evaluated from its complete exported package
- **THEN** a fresh Isaac/Arena environment runs actual closed-loop actions and native success is reported separately from reward and offline losses; no training session is created for scoring.

### Requirement: Evaluation results and feedback remain separate
Evaluation SHALL report actual success, collisions/constraints where supported, completion time, fall/tracking metrics, future-observation errors and horizon degradation for WAMs, plus latency tails/control rate and resource usage. Optional rollout recording SHALL preserve native outcomes through the existing dataset path. Frozen held-out benchmarks SHALL not be admitted into training automatically.

#### Scenario: Evaluation results and feedback remain separate is exercised
- **WHEN** An evaluation reveals failed episodes and a subsequent collection run records similar failures
- **THEN** only explicitly authorized collection data enters a new version, and benchmark identities and original results remain unchanged.

### Requirement: Local and Ray qualification with upstream comparison
Every required reference SHALL have documented runnable local commands and appropriate Ray Jobs qualification using existing execution profiles, GPU placement and headless/visualized modes. Record actual updates, checkpoint resume, clean export/reload, held-out native outcomes and matched upstream comparisons when equivalent. Smoke tests, mock evidence, pretrained-only and scripted successes SHALL be labeled distinctly. Resource-gated items stay open until real evidence; no unapproved compute rental or large downloads.

#### Scenario: Local and Ray qualification with upstream comparison is exercised
- **WHEN** A reference trains locally and a Ray smoke/learning run uses the same scenario
- **THEN** logs record versions, seed, budget, updates, task outcomes, resources and artifact identity, without redundant CPU copies or requiring visualization to train.

### Requirement: Tutorials and no regression
NexuMLTutorial rg/robotics SHALL document public generic component authoring, simulator-generated datasets, LeRobot/Lance export and reading, temporal windows, simulator-free offline fitting, independent evaluation and local/Ray execution. Tutorials SHALL use public/minimal components and not depend on proprietary NexuLibrary. NexuML and NexuLibrary SHALL retain typed discovery, documented scenario conventions, optional dependencies and classical/supervised regression coverage.

#### Scenario: Tutorials and no regression is exercised
- **WHEN** A clean user follows the tutorial on a supported runtime and runs an existing non-robotics scenario
- **THEN** the documented path works without private library or physical robot, and generic functionality remains intact.

### Requirement: Standalone scoped acceptance and traceability
This change SHALL own its six-workstream delivery checklist and specify exact baseline and related requirements without modifying or duplicating existing implementation machinery. Existing roadmap/archived evidence SHALL remain intact; reuse only revision-compatible receipts and do not close unrelated gates. No NexuFL changes, automatic deployment or physical actuation are required.

#### Scenario: Standalone scoped acceptance and traceability is exercised
- **WHEN** The proposal is implemented and reviewed
- **THEN** a revision-bound matrix maps each requirement to tests, commands and evidence or explicit resource/device blocker, while original proposals and unrelated gates remain unchanged.
