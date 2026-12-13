# Composable robotics library and scenario migration

## ADDED Requirements

### Requirement: Exact component ownership and scenario inventory
NexuLibrary SHALL use the target source, scenario, test and report layout in robotics-layout.md, separating reusable robots, tasks, models, training presets, data and evaluation from executable scenario compositions. The file inventory and migration map are the implementation contract. New files SHALL contain concrete supported functionality, not speculative stubs; conditional entries SHALL have explicit feasibility/status and no existing workflow SHALL be silently lost. Generic algorithms, data/recorder/arena/viewer integrations and lifecycle SHALL remain in NexuML/public library; native upstream implementations SHALL be reused.

#### Scenario: A different learning method is selected
- **WHEN** A user replaces a PPO configuration with TD3, ACT or a compatible VLA/WAM in a task scenario
- **THEN** the same verified robot/task/success and evaluation definitions are composed through existing ScenarioSpec and component contracts; only required model/training/data/input bindings change, and no copied simulator, trainer or evaluator is introduced.

#### Scenario: A different compatible robot is selected
- **WHEN** The same task family is composed with a verified embodiment
- **THEN** explicit native action/controller/sensor contracts are validated, task-native mappings are declared, and unsupported combinations fail before learning rather than silently mapping incompatible controls.

### Requirement: Behavior-preserving migration and portable artifacts
The existing SO-101 reach, imitation, Arena train/eval, cube-stack scratch/warmstart, visual/distillation, ACT variants, SmolVLA paired/single, LeWAM stages/action-only and Cosmo workflows and G1 locomotion/distillation SHALL migrate with original task/revision and model/data/asset provenance. Preserve supported MuJoCo references. Old artifact imports and registered identities SHALL remain compatible or have documented versioned migration with verified parity. Reusable factories and resources SHALL be importable from installed packages on local and Ray workers, not depend on checkout-relative sibling scripts. Only remove obsolete paths after regression/reproduction verification.

#### Scenario: An existing checkpoint is loaded after migration
- **WHEN** The user resumes training or loads the exported fixed policy with its compatible task
- **THEN** the old artifact is restored or explicitly migrated with verified seeded actions/observations and equivalent behavior, native identities and legacy evaluation conditions remain traceable, and a fresh worker can resolve needed definitions without a private test checkout.

### Requirement: Small scenarios and runtime-configured variants
Executable scenario files SHALL primarily compose existing typed definitions and expose supported scenario entry points. Local/Ray, camera choices, checkpoints, data roots/splits, model settings and viewer opt-in SHALL be explicit settings using existing config/override mechanisms, not copied implementations. Models SHALL not hardcode task-specific scenes, episode ranges, fixed runtime instructions or device placement. No second compiler, trainer, config language or generic robotics abstraction hierarchy.

#### Scenario: A user switches local to Ray or headless to viewed execution
- **WHEN** An unchanged compatible training, play or evaluation scenario is run with another supported execution/view setting
- **THEN** the model/task/data semantics remain unchanged and the existing runtime performs placement, visualization and lifecycle; no scenario duplication or implicit viewer permission is required.
