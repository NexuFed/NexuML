# SO-101 reusable NexuLibrary examples

## ADDED Requirements

### Requirement: Shared SO-101 task and state PPO baseline
NexuLibrary SHALL reuse the existing SO-101 native task, embodiment, action adapters, physical contact/release success and Arena configurations. Provide a reproducible state-based PPO-from-scratch baseline (separate Gaussian MLP actor/critic, starting widths 256/256/128 ELU or documented native equivalent) and preserve the existing imitation-initialized pick-and-place scenario. Explicitly identify privileged observations, joint targets and the six-action interface.

#### Scenario: Shared SO-101 task and state PPO baseline is exercised
- **WHEN** The state teacher trains on a native SO-101 manipulation task
- **THEN** real PPO updates, fresh home-pose held-out outcomes and a native comparable baseline are recorded; a scripted or preloaded actor does not establish from-scratch learning.

### Requirement: Camera PPO and visual distillation references
NexuLibrary SHALL provide separately runnable camera/proprioception PPO-from-scratch and frozen-teacher visual distillation examples using reusable visual encoders, native reward/task and declared critic privilege. Compare against state teacher without claiming matched sensors where different.

#### Scenario: Camera PPO and visual distillation references is exercised
- **WHEN** Both visual learners execute the same held-out manipulation task
- **THEN** their deployed actor cannot access object ground truth and the report separately records task success, compute, inference rate and any underperformance.

### Requirement: One simulated SO-101 dataset pipeline
NexuLibrary SHALL provide runnable dataset configurations for simulated teleop, scripted/IK expert, state PPO rollout, Mimic, conversion and augmentation using Workstream 2. At least one successful entirely synthetic native dataset with synchronized front/wrist RGB, joint states, commanded actions, language/task, timestamps and outcomes SHALL be created in both LeRobot and Lance. Include deterministic light augmentation and source-aware splits.

#### Scenario: One simulated SO-101 dataset pipeline is exercised
- **WHEN** The same generated dataset is opened from both storage backends
- **THEN** ACT, SmolVLA and LeWAM can consume their required fields and windows without collecting real data or starting simulation during offline training.

### Requirement: ACT, SmolVLA and LeWAM end-to-end references
NexuLibrary SHALL expose distinct runnable scenarios for ACT training from scratch, fine-tuning a real pretrained SmolVLA checkpoint, and a lightweight maintained LeWAM world-action reference (train from scratch or documented compatible checkpoint adaptation). Use actual native objectives; LeWAM future observation and action outputs SHALL be evaluated separately, and action-conditioned dynamics only if supported. Freeze exact versions/licenses and verify compatible camera/action schema.

#### Scenario: ACT, SmolVLA and LeWAM end-to-end references is exercised
- **WHEN** Each model is trained on the synthetic SO-101 data, checkpointed, resumed and exported
- **THEN** real optimization, offline held-out losses and independent closed-loop Isaac Lab-Arena evaluation on the matching task are recorded. No toy substitute or successful dataset capture counts as trained-model proof.

### Requirement: Language conditioning and comparable outcomes
Extend the existing manipulation environment to a small multi-object or multi-goal task with distinct instructions and frozen held-out conditions. Preserve single-task ACT/state references; compare language-conditioned models only on compatible contracts. Use native physical task-success predicates rather than return or video aesthetics.

#### Scenario: Language conditioning and comparable outcomes is exercised
- **WHEN** A SmolVLA policy receives two different valid task instructions in comparable scenes
- **THEN** instruction-conditioned success and failure are measured, and the report distinguishes functional smoke tests from measured learning quality.
