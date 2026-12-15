## RENAMED Requirements

- FROM: `### Requirement: Complete locked workspace image`
- TO: `### Requirement: Public runtime images resolve compatible dependencies`

## MODIFIED Requirements

### Requirement: Public runtime images resolve compatible dependencies

Training images SHALL include the workspace core and public library with the supported generic training extras, retain verified CUDA training variants and identify the actual Python, OS, accelerator and package inventory. Builds and consumers SHALL use compatible declared dependencies without mandatory software version locks, exact release pins, development branch references or a required lockfile. Artifact identity and device compatibility SHALL remain verifiable.

#### Scenario: Complete environment is built
- **WHEN** a build resolves a compatible environment with no project lockfile supplied
- **THEN** the core, public library, CLI and declared training extras import successfully. Record the resolved inventory and verify the selected native accelerator stack before claiming GPU support.

#### Scenario: Lockfile is stale
- **WHEN** a checkout contains a stale development lockfile
- **THEN** image preparation resolves compatible runtime dependencies from the declared metadata and records the actual environment without requiring the lockfile.

#### Scenario: An incompatible runtime is resolved
- **WHEN** an essential import, native interface or required functional check fails
- **THEN** identify the incompatibility and withhold that profile without silently replacing the platform or publishing a failed build.

### Requirement: Robotics image and private inputs

The robotics runtime SHALL reuse the compatible vendor simulator, Isaac Lab and the applicable robot-data and MuJoCo stack. Public images SHALL exclude experiments, private libraries, customer-specific dependencies, datasets and credentials. The normal scenario registry SHALL discover compatible external projects provisioned by the operator.

#### Scenario: Robotics runtime is selected
- **WHEN** the robotics image is built from the current revision
- **THEN** the compatible Isaac Lab, MuJoCo and robot-data stack is available and the image reuses the simulator in the vendor base.

#### Scenario: The same robotics image serves different projects
- **WHEN** two workers use distinct approved external projects on the same compatible image
- **THEN** each sees only its configured scenario environment and can run a bounded operation without embedding the project or its private requirements in the image.

### Requirement: Public scenarios consume shared project dependency profiles

Public scenarios SHALL use compatible project declarations without mandatory locks, per-example dependencies frozen to one release or author-managed wheels. MuJoCo SHALL remain selectable without Isaac Sim or Kit, and standalone Isaac SHALL NOT require LeRobot. A missing upstream dependency SHALL be reported without substituting a private or repackaged artifact.

#### Scenario: A user installs the public MuJoCo path
- **WHEN** the current project profile is installed on a clean compatible host
- **THEN** the stock MuJoCo scenario runs without Kit, private packages, a local upstream checkout or an independent example dependency graph.
