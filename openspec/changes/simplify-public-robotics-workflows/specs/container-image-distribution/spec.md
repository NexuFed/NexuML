# Spec Delta

## ADDED Requirements

### Requirement: Refresh selects a compatible GPU profile
Profile refresh SHALL retain the cu128 line and automatically evaluate supported cu13 candidates newest first against project declarations, official distributions and the intended hardware. Only a built candidate verified on the target RTX SHALL replace a working current profile. A driver version or successful dependency resolution alone SHALL NOT count as runtime verification.

#### Scenario: Newest published candidate is incompatible
- **WHEN** a newer cu13 candidate lacks compatible provider wheels or fails native execution on the intended GPU
- **THEN** refresh records the incompatibility and tests the next eligible candidate; if none pass, it retains the last verified selection without claiming a new result.

### Requirement: Public scenarios consume shared project dependency profiles
The public scenarios SHALL select project-declared dependencies from the workspace uv-generated lock, without per-example locks or author-managed wheels. MuJoCo SHALL be selectable without Isaac Sim or Kit, and Isaac SHALL NOT require LeRobot. A missing upstream dependency SHALL be reported without substituting a private or repackaged artifact.

#### Scenario: A user installs the public MuJoCo path
- **WHEN** the selected project profile is installed on a clean compatible host
- **THEN** the stock MuJoCo scenario runs without Kit, private packages, a local upstream checkout, or a separately maintained example dependency graph.

### Requirement: Private workstation and training consume the verified image
The private Isaac image SHALL support full editor authoring with WebRTC and headless Isaac Lab training. Its build SHALL derive compatible versions from maintained profiles and upstream distributions, not a manually staged checkout or cached private wheels. Both deployment manifests SHALL select the same verified immutable image. Ordinary public Ray Jobs SHALL NOT require it.

#### Scenario: Trusted image is built and promoted
- **WHEN** a private image is built from the resolved declarations and the existing release process permits publication
- **THEN** the exact image tested for GPU headless training and private editor availability is published privately and referenced by digest by both consumers; public tags do not expose it.

#### Scenario: Clean build cannot obtain required binaries
- **WHEN** a required binary dependency is absent from the allowed upstream sources
- **THEN** the build identifies the unsatisfied package or version, leaves the working image intact and does not publish an unverified substitute.
