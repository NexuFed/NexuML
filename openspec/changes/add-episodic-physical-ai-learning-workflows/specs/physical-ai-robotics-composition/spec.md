# Composable robotics library and scenario migration

## ADDED Requirements

### Requirement: Exact component ownership and scenario inventory
NexuLibrary SHALL follow the source, scenario, test and report inventory and migration map in robotics-layout.md. Separate reusable robots, tasks, models, training presets, data and evaluation from executable scenarios. Keep generic algorithms, data, recorder, Arena, viewer integrations and lifecycle in NexuML/public library and reuse native upstream implementations.

#### Scenario: The implementation is checked against the inventory
- **WHEN** reviewers compare the delivered files to the migration map
- **THEN** new files provide concrete functionality, conditional entries state feasibility and status, and no existing workflow is silently lost or replaced by a stub.

#### Scenario: A different learning method is selected
- **WHEN** A user replaces a PPO configuration with TD3, ACT or a compatible VLA/WAM in a task scenario
- **THEN** the same verified robot/task/success and evaluation definitions are composed through existing ScenarioSpec and component contracts; only required model/training/data/input bindings change, and no copied simulator, trainer or evaluator is introduced.

#### Scenario: A different compatible robot is selected
- **WHEN** The same task family is composed with a verified embodiment
- **THEN** explicit native action/controller/sensor contracts are validated, task-native mappings are declared, and unsupported combinations fail before learning rather than silently mapping incompatible controls.

### Requirement: Behavior-preserving migration and portable artifacts
All existing workflows SHALL retain task revisions and model, data and asset provenance. Old artifact imports and registered identities SHALL remain compatible or have a documented versioned migration with verified parity. Local and Ray workers SHALL resolve factories and resources from installed packages without checkout-relative scripts.

#### Scenario: Obsolete paths are removed
- **WHEN** a migration replaces old paths
- **THEN** first verify regression and reproduction for affected SO-101 reach, imitation, Arena train/eval, cube-stack scratch/warmstart, mixed-goal PPO, visual/distillation, ACT variants, SmolVLA paired/single, LeWAM stages/action-only, Cosmo, G1 locomotion/distillation and supported MuJoCo references.

#### Scenario: An existing checkpoint is loaded after migration
- **WHEN** The user resumes training or loads the exported fixed policy with its compatible task
- **THEN** the old artifact is restored or explicitly migrated with verified seeded actions/observations and equivalent behavior, native identities and legacy evaluation conditions remain traceable, and a fresh worker can resolve needed definitions without a private test checkout.

### Requirement: Small scenarios and runtime-configured variants
Scenarios SHALL compose typed definitions through supported entry points and existing overrides for local/Ray, cameras, checkpoints, data roots/splits, models and viewing. Models SHALL NOT hardcode scenes, episode ranges, instructions or devices. Do not duplicate implementations or introduce another compiler, trainer, config language or robotics abstraction hierarchy.

#### Scenario: A user switches local to Ray or headless to viewed execution
- **WHEN** An unchanged compatible training, play or evaluation scenario is run with another supported execution/view setting
- **THEN** the model/task/data semantics remain unchanged and the existing runtime performs placement, visualization and lifecycle; no scenario duplication or implicit viewer permission is required.

### Requirement: Explicit scenario inputs
Executable scenarios SHALL own experiment choices. NexuML, its public library and reusable NexuLibrary components SHALL accept explicit values without consulting robot-specific environment variables. Normal documented runs SHALL work without robot-specific exports. Any legacy translation SHALL be isolated to the relevant scenario entry point, documented and unable to silently override explicit choices.

#### Scenario: An inherited setting conflicts with a requested run
- **WHEN** a caller constructs the same task twice for different suites in one interpreter and repeats it in a fresh worker with stale robot variables
- **THEN** the explicit inputs determine the same resolved configuration on both workers, with no cross-run mutation, and the original evaluation and action contracts survive serialization.

#### Scenario: A selection determines multiple fields
- **WHEN** an operator selects a model, camera configuration, action horizon or evaluation suite
- **THEN** the scenario resolves all dependent fields together and reports the effective non-secret choices before execution.
- **AND** invalid combinations and missing required inputs fail with a useful message before starting the simulator or a training job.

#### Scenario: A user selects validation instead of a reserved suite
- **WHEN** the same exported policy is evaluated on validation and on an explicitly requested reserved suite
- **THEN** each report has the correct task identity, revision, condition IDs, seeds, perturbations and episode budget, and the immutable policy is unchanged.
- **AND** the default tutorial path uses development or validation starts and cannot consume reserved scoring starts accidentally.
