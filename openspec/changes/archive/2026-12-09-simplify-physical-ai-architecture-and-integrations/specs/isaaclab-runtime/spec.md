## MODIFIED Requirements

### Requirement: Isaac uses a reproducible isolated compatibility profile

The primary Physical AI Python environment SHALL be isolated from unrelated workloads, not divided by task or algorithm. Isaac Lab/Sim, TorchRL and LeRobot SHALL share the workspace lock. PhysX and Newton MJWarp remain distinct task/backend selections with independent native proof. A prerequisite conflict SHALL NOT cause a silent backend change, downgrade or second installation.

#### Scenario: The approved candidate profile is prepared
- **WHEN** preparing the primary group on the supported Linux platform
- **THEN** the lock fixes dependency resolution and native run metadata records installed source/build identities where available, Python, simulator, Torch/CUDA and OS/container identity. Only demonstrated combinations are called tested.

#### Scenario: The installation cannot satisfy the profile
- **WHEN** a backend cannot resolve or run within that environment
- **THEN** the failing dependency or runtime prerequisite is identified without mutating unrelated environments or treating another backend as proof.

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

### Requirement: Installation reuses the existing NVIDIA development container

The existing NVIDIA DevContainer SHALL run the primary locked workspace, editable NexuML packages and native tools via an explicit project interpreter, without installing into `/env`, requiring an additional worker container or using fixed worker mount paths.

#### Scenario: An operator prepares a profile inside the development container
- **WHEN** the documented setup is executed
- **THEN** native and NexuML commands use the selected project interpreter and record installed identities without modifying the project lock or another environment.

#### Scenario: Inherited workspace settings target the shared environment
- **WHEN** inherited settings redirect installs or CUDA library resolution elsewhere
- **THEN** setup explicitly selects the intended environment or fails before mutation.

### Requirement: Profile mismatches fail without replacing dependencies or assets

Runtime checks SHALL distinguish task/backend compatibility, asset/reset-data integrity and exact continuation identity from installed dependency provenance. Incompatible selections SHALL fail before interaction, without upgrading dependencies, switching physics or reinterpreting earlier checkpoints. Pinned asset content SHALL be verified before trusted-format loading; missing Git LFS content SHALL be diagnosed explicitly.

#### Scenario: An installed task is selected with a missing prerequisite
- **WHEN** the required task/backend, dependencies or verified asset content are unavailable
- **THEN** the job identifies the mismatch and does not change the installation, fetch a substitute robot or execute policy actions.

#### Scenario: A vial-placement task is selected in the EA environment
- **WHEN** the installed NexuLibrary vial application requires the qualified Newton backend
- **THEN** the runtime rejects an incompatible backend or unverified asset/reset data. The owning Isaac backend change verifies the application case once available.
