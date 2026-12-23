## Purpose

Establish whether one supervised SO-101 policy uses language to choose among visible objects, destinations and manipulation skills on unseen scenes.

## ADDED Requirements

### Requirement: Paired scenes and demonstrations

The private scenario SHALL support two visible, physically reachable trays with distinct colors in the same scene. Collection SHALL restore a common physical start for each instruction, balance tray sides and preserve scene ancestry across splits. The deployed actor SHALL receive only declared RGB views, joint feedback and instruction text.

#### Scenario: Destination swap
- **WHEN** the teacher executes red-to-yellow and red-to-purple from the same layout
- **THEN** initial scene state and camera geometry agree, only the requested destination changes, and each trajectory is labelled and scored against its own tray

#### Scenario: Failed pair and split leakage
- **WHEN** a takeover fails, a duplicate path appears or a scene derivative crosses splits
- **THEN** retain failure provenance, exclude incomplete pairs from the balanced reference, report duplicate coverage and reject cross-split ancestry before fitting

### Requirement: Compatible capture and action semantics

Capture SHALL preserve rectangular camera dimensions, calibration, physical timing, pre-action observations and executed targets. The scenario SHALL offer continuous jaw position control alongside existing binary control and validate the declared command mapping end to end.

#### Scenario: Continuous replay
- **WHEN** a teacher commands intermediate jaw positions and a complete grasp, carry and release
- **THEN** finalized data reconstruct ordered physical targets within documented numerical tolerance, preserve intermediate setpoints and reproduce native placement on verified starts

#### Scenario: Backward compatibility
- **WHEN** an existing square-camera binary package is loaded
- **THEN** its original camera geometry, jaw mapping and task predicate remain unchanged and a mismatched continuous contract is rejected

### Requirement: Supervised specialist and pooled fits

The existing scenario workflow SHALL train pretrained SmolVLA on selected task subsets and balanced pooled windows with train-only calibration, explicit effective batch and optimizer budgets, and episode-local padding. A pooled export SHALL serve all trained instructions without switching weights, calibration or control logic.

#### Scenario: Matched training and restoration
- **WHEN** specialists and a pooled model train from the same eligible cohort and pretrained revision
- **THEN** report actual exposure per task, prove a real resumed optimizer update and reproduce checkpoint commands from the standalone export on identical inputs and noise

#### Scenario: Language reaches the actor
- **WHEN** two valid instructions or their held-out paraphrases are supplied on a fixed scene
- **THEN** the expected text reaches the tokenizer and the actor receives no privileged goal, task-specific action override, teacher phase or scene identifier
- **AND** missing or unknown instructions fail explicitly

### Requirement: Independent instruction-conditioned evidence

Evaluation SHALL score the same immutable export on paired unseen scenes with balanced tray sides, canonical prompts and held-out paraphrases. It SHALL distinguish individual success, both instructions successful on the same scene, wrong object, wrong destination and physical failure. Playback and expert controls SHALL remain separate.

#### Scenario: Wrong tray
- **WHEN** the requested cube settles in the other tray
- **THEN** the episode fails and is counted as a destination error even if grasp and transport succeeded

#### Scenario: Native success
- **WHEN** the policy grasps, lifts, transports and releases the requested cube within the native horizon
- **THEN** success requires physical containment in the requested tray and stable settling for 0.5 seconds, with no evaluator intervention

#### Scenario: Held-out combination
- **WHEN** blue-to-purple is reserved for compositional evaluation
- **THEN** no demonstration, paraphrase or derivative of that combination enters training or selection and its result is reported separately from trained instructions

#### Scenario: Distinct skills
- **WHEN** stacking or push enters a pooled run
- **THEN** require its own native predicate, paired instruction controls and per-skill results, keeping destination selection distinct from acquisition of a new skill
