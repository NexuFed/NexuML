# physical-ai-robotics-composition Specification

## Purpose

Separate reusable robotics components from executable scenarios and make scenario inputs, resources and artifacts explicit. The [robotics layout and migration map](../../changes/archive/2026-12-22-add-episodic-physical-ai-learning-workflows/robotics-layout.md) records the affected workflows.

## Requirements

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

### Requirement: Operator-selected recipe inputs and run directory
The existing scenario-file CLI SHALL accept typed recipe arguments with `--param` before constructing the scenario. It SHALL accept `--run-dir` for an explicitly named run's default output locations using existing log and artifact resolution, without changing input path resolution, enabling logging backends, or changing the behavior of calls that omit the new flags.

#### Scenario: An operator selects a data path or learner
- **WHEN** the operator passes ACT's `data_path` or joint reach's `algorithm` using `--param`
- **THEN** the recipe binds that choice before reading dataset partitions or choosing the learner and batch geometry; the effective parameters are recorded.
- **AND** unknown or invalid arguments fail with an actionable diagnostic before training, while `-O` remains available for independent settings on the built scenario.

#### Scenario: An operator enables local logging for a named run
- **WHEN** a new run is assigned `--run-dir` and TensorBoard or local MLflow is enabled
- **THEN** enabled default logs, checkpoints and supported policy exports use that directory; TensorBoard defaults to `.experiments/tensorboard` under it, and custom relative destinations resolve under it.
- **AND** explicitly absolute destinations and remote tracking URIs remain as configured; another run's files or configuration are not changed.

#### Scenario: A run directory already holds results
- **WHEN** a fresh launch targets a populated run directory, or two fresh launches attempt to claim the same run
- **THEN** the conflicting launch fails without modifying existing results.
- **AND** resume requires an explicit compatible trainer checkpoint, retains the saved run's lineage, and does not overwrite prior policy exports.

### Requirement: Explicit recording and dataset handoff
Collection and conversion SHALL remain separate from fitting. `nexuml export-dataset` SHALL bind `--param` to a maintained dataset recipe's Python arguments. Conversion SHALL report the finalized absolute dataset path and actual episode counts by split for use as a recipe input.

#### Scenario: A recorded dataset is used from another directory
- **WHEN** an operator records fresh SO-101 demonstrations, supplies both HDF5 paths to the dataset recipe through `nexuml export-dataset`, and passes the finalized LeRobot Lance path to ACT
- **THEN** ACT reads the declared episode partitions from that path independently of the caller's working directory and fits without starting Isaac.
- **AND** raw attempts, filtering and the independent scoring starts retain their original identities.

### Requirement: Pinned resource fetching
Recipes SHALL resolve locally available data, models and assets and report missing inputs before learning starts. `--fetch-missing` SHALL fetch only approved resources with a declared source and immutable revision, reusing supported loaders and caches without changing local reader behavior or substituting versions.

#### Scenario: A SmolVLA snapshot is missing
- **WHEN** the selected SmolVLA recipe's pinned policy or backbone/processor snapshot is missing
- **THEN** the launch reports the missing input and a recovery action without downloading unless explicitly requested and approved.
- **AND** an approved fetch obtains only the required pinned resources, verifies them before use, and records the local snapshot identities supplied to the existing loader. A subsequent run can use the verified local copies without another download.
