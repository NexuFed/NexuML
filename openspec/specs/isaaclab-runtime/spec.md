# isaaclab-runtime Specification

## Purpose

Provide optional Isaac Lab GPU simulation with reproducible prerequisites, portable configuration, and execution-local resource ownership while retaining ordinary NexuML workflows.

## Requirements

### Requirement: Isaac uses a reproducible isolated compatibility profile

The primary Physical AI Python environment SHALL be isolated from unrelated workloads, not divided by task or algorithm. Isaac Lab/Sim, TorchRL and LeRobot SHALL share the workspace lock. PhysX and Newton MJWarp remain distinct task/backend selections with independent native proof. A prerequisite conflict SHALL NOT cause a silent backend change, downgrade or second installation.

#### Scenario: The approved candidate profile is prepared
- **WHEN** preparing the primary group on the supported Linux platform
- **THEN** the lock fixes dependency resolution and native run metadata records installed source/build identities where available, Python, simulator, Torch/CUDA and OS/container identity. Only demonstrated combinations are called tested.

#### Scenario: The installation cannot satisfy the profile
- **WHEN** a backend cannot resolve or run within that environment
- **THEN** the failing dependency or runtime prerequisite is identified without mutating unrelated environments or treating another backend as proof.

### Requirement: Prerequisites and downloads require explicit operator action

The integration SHALL diagnose missing runtime, GPU/graphics access, assets, or incompatible prerequisites before a long training run. It SHALL NOT install system packages, change drivers, accept licenses, or download simulators/assets during ordinary discovery or CPU tests. Setup documentation SHALL identify approved asset locations, caching, disk requirements, and network/license needs.

#### Scenario: GPU management visibility does not establish simulator usability
- **WHEN** a GPU is listed but CUDA, Vulkan/graphics access, or simulator startup fails
- **THEN** the run reports the failing prerequisite without claiming hardware compatibility or falling back to CPU simulation

#### Scenario: An asset is unavailable
- **WHEN** an approved task asset cannot be resolved from the configured source/cache
- **THEN** the run identifies the missing asset and setup action without substituting another robot

### Requirement: Provider configuration remains portable without Isaac

Portable Isaac definitions SHALL identify task, native config/bindings, physics, observation/action semantics and control timing without requiring authors to enter a dependency commit. Registry discovery, restoration and contract description SHALL work without native imports or live handles. Actual runtime and task source identities SHALL be recorded at execution; asset integrity and exact checkpoint continuation checks remain required.

#### Scenario: Discovery runs in a normal CPU environment
- **WHEN** Isaac imports are blocked during discovery and configuration restoration
- **THEN** installed reference definitions and their static contracts remain available without simulator allocation. SO-101 application recipes are discovered from NexuLibrary when it is installed.

#### Scenario: Runtime and declared contract disagree
- **WHEN** shape, dtype, units, action meaning, joint order or control period differs
- **THEN** execution fails before collection without silently rewriting the policy contract.

### Requirement: One runtime owns one native batch

The provider SHALL build one native Isaac batch per selected simulation worker at its declared device and width. Environment axes SHALL NOT enter feature shapes. The training/execution layer SHALL reject generically invalid placement and the provider SHALL reject unsupported native topology before allocation. Qualified direct and independent placements retain their existing resource ownership.

#### Scenario: A batched state task starts
- **WHEN** a supported direct run requests N environments on one GPU
- **THEN** one simulation owns N episodes, with GPU-resident tensors and correctly shaped rewards/flags; no outer vectorizer builds N applications.

#### Scenario: An unsupported topology is requested
- **WHEN** a selection requires unsupported concurrent contexts, asynchronous on-policy batches or an unqualified device combination
- **THEN** configuration fails before native startup. A validated separate learner or remote simulator is not rejected solely for being separate.

### Requirement: Shutdown releases only owned resources

Runtime and launcher resources SHALL close on completion, initialization failure, training failure, and cancellation. Shutdown SHALL be idempotent, preserve a primary exception when cleanup also fails, and avoid terminating caller-owned resources. Live handles SHALL NOT enter scenario serialization, checkpoints, or policy packages.

#### Scenario: Construction fails after launcher startup
- **WHEN** task construction raises after acquiring simulator resources
- **THEN** all acquired owned resources are released and the original failure remains visible

#### Scenario: Cancellation and cleanup both fail
- **WHEN** cancellation is followed by an encoder, environment, or launcher close error
- **THEN** cancellation remains the primary outcome with cleanup failure recorded and no false successful completion

### Requirement: Accepted fast shutdown follows the whole job

The operator-approved fast-shutdown profile SHALL finish environment cleanup, checkpoints/exports and explicit logger finalization before public application close. It SHALL preserve success, failure, explicit exit and interrupt status without modifying upstream or promising Python `atexit` cleanup.

#### Scenario: Kit requires process-terminating shutdown
- **WHEN** an Isaac job completes or raises after application startup
- **THEN** the normal Python job unwinds and finalizes before public fast close, with an explicit truthful exit status
- **AND** a job outside the owned process scope or using an existing caller-owned application is rejected before native allocation

### Requirement: Installation reuses the existing NVIDIA development container

The existing NVIDIA DevContainer SHALL run the primary locked workspace, editable NexuML packages and native tools via an explicit project interpreter, without installing into `/env`, requiring an additional worker container or using fixed worker mount paths.

#### Scenario: An operator prepares a profile inside the development container
- **WHEN** the documented setup is executed
- **THEN** native and NexuML commands use the selected project interpreter and record installed identities without modifying the project lock or another environment.

#### Scenario: Inherited workspace settings target the shared environment
- **WHEN** inherited settings redirect installs or CUDA library resolution elsewhere
- **THEN** setup explicitly selects the intended environment or fails before mutation.

### Requirement: Container recreation remains operator-controlled

Setup SHALL distinguish prepared configuration from the running container, preserve pre-existing staged work and require operator-approved timing for rebuild/recreation. It SHALL diagnose effective GPU/graphics, driver, resource and cache prerequisites without restarting active experiments. Standing EULA approval SHALL NOT imply optional telemetry consent.

#### Scenario: Prepared graphics configuration is not active
- **WHEN** the current container lacks the selected profile's OS or graphics prerequisites
- **THEN** setup identifies the required recreation and remains blocked until the operator approves its timing
- **AND** CUDA-only Newton execution is not reported as successful RTX/Vulkan validation

### Requirement: Startup follows the selected profile's verified launch contract

Simulator-owning jobs SHALL use the selected pinned profile's supported import/launch order with one owned simulation per process. Isaac Sim startup SHALL satisfy the documented application-before-Torch rule or retain a source-justified, native-tested version-specific exception. Kit-less Newton SHALL NOT allocate an Isaac Sim app. Portable operations and completed-budget resume SHALL allocate none.

#### Scenario: The existing entrypoint conflicts with launch guidance
- **WHEN** the TorchRL audit finds imports preceding the application launch
- **THEN** a tested supported bootstrap or an evidenced pinned-version exception resolves the gate
- **AND** an unexplained mismatch remains incomplete rather than receiving a correctness claim

#### Scenario: A kit-less tutorial job exits or is cancelled
- **WHEN** the owned Newton runtime finishes, fails or receives cancellation
- **THEN** public cleanup releases its resources and finalizes loggers with truthful status without invoking the EA Kit fast-close path

### Requirement: Profile mismatches fail without replacing dependencies or assets

Runtime checks SHALL distinguish task/backend compatibility, asset/reset-data integrity and exact continuation identity from installed dependency provenance. Incompatible selections SHALL fail before interaction, without upgrading dependencies, switching physics or reinterpreting earlier checkpoints. Pinned asset content SHALL be verified before trusted-format loading; missing Git LFS content SHALL be diagnosed explicitly.

#### Scenario: An installed task is selected with a missing prerequisite
- **WHEN** the required task/backend, dependencies or verified asset content are unavailable
- **THEN** the job identifies the mismatch and does not change the installation, fetch a substitute robot or execute policy actions.

#### Scenario: A vial-placement task is selected in the EA environment
- **WHEN** the installed NexuLibrary vial application requires the qualified Newton backend
- **THEN** the runtime rejects an incompatible backend or unverified asset/reset data. The owning Isaac backend change verifies the application case once available.
