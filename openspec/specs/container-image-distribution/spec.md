# container-image-distribution Specification

## Purpose

Defines reproducible CUDA images built from the same NexuML workspace revision, with separate training and robotics profiles.

## Requirements

### Requirement: Complete locked workspace image

The Python 3.13 training images SHALL install the locked `nexuml` and `nexuml-library` workspace packages and the `classic`, `dev`, and `rl-worker` dependencies. They SHALL offer the existing CUDA 12.8 release and a current CUDA 13 release without native robotics packages. The images SHALL identify their NexuML, Python, Ubuntu, and CUDA versions and SHALL target Linux AMD64.

#### Scenario: Complete environment is built

- **WHEN** the container image is built from a current repository revision
- **THEN** both `nexuml` and `nexuml_library` import from the image environment
- **AND** dependencies selected by the image's extras are installed from the committed lockfile.
- **AND** the container-specific binary-only hash lock selects a PyTorch backend matching the image's declared CUDA runtime without constraining public package consumers.

#### Scenario: Lockfile is stale

- **WHEN** project metadata requires a dependency resolution that is not represented by the committed lockfile
- **THEN** the image build fails rather than resolving an uncommitted environment.

### Requirement: Robotics image and private inputs

The CUDA 13.0 robotics image SHALL use the vendor Isaac Sim base and the locked `isaac-image` group. All images SHALL keep experiment data, private scenario libraries, and credentials outside their layers.

#### Scenario: Robotics runtime is selected

- **WHEN** the robotics image is built from the current revision
- **THEN** it includes Isaac Lab, MuJoCo, and the robot-data stack
- **AND** it reuses the simulator in the vendor base.

### Requirement: GPU-independent image construction

The container image SHALL build and complete its installation checks without access to an NVIDIA GPU. GPU-dependent execution SHALL remain available when the resulting image is run with a compatible NVIDIA driver and container runtime.

#### Scenario: Trusted runner has no GPU assigned

- **WHEN** the image workflow runs on `ubuntu-latest` without exposing a GPU to the build
- **THEN** image construction and package verification complete without invoking GPU hardware.

#### Scenario: User starts a GPU container

- **WHEN** a user runs the published image with NVIDIA GPU access
- **THEN** the installed CUDA-enabled PyTorch environment can discover the GPU without rebuilding the image.

### Requirement: Trusted container workflow

The repository SHALL provide a dedicated container workflow that runs on `ubuntu-latest` for pushes to `main`, semantic `vX.Y.Z` tags, and explicit manual dispatches. The workflow SHALL NOT execute the expensive Docker build from pull-request code.

#### Scenario: Integrated change reaches main

- **WHEN** a commit is pushed to `main`
- **THEN** `ubuntu-latest` builds and verifies both training profiles from that exact commit.

#### Scenario: Maintainer validates a revision manually

- **WHEN** a maintainer dispatches the workflow for a trusted revision
- **THEN** `ubuntu-latest` builds and verifies the image without publishing registry tags.

#### Scenario: Pull request changes the Docker build

- **WHEN** unmerged pull-request code changes the Dockerfile or workspace dependencies
- **THEN** the container workflow does not execute that code or expose registry publication credentials.

### Requirement: Verification precedes publication

The workflow SHALL verify that the built image contains importable core and library packages, exposes the NexuML CLI, reports the expected Python and CUDA versions, and has a usable default command before publishing any tag.

#### Scenario: Image verification succeeds

- **WHEN** the built image passes all package, CLI, version, and startup checks
- **THEN** a trusted push run may publish the verified image.

#### Scenario: Image verification fails

- **WHEN** any required package, CLI, version, or startup check fails
- **THEN** the workflow fails that profile and publishes no image tag for it.

### Requirement: GHCR publication uses explicit CUDA variants

Successful trusted push runs SHALL publish to `ghcr.io/nexufed/nexuml` using repository-scoped GitHub credentials. Every published tag SHALL include the exact CUDA patch version, and the workflow SHALL NOT publish an unqualified `latest` tag.

#### Scenario: Main image is published

- **WHEN** a verified commit is pushed to `main` with CUDA `12.8.1`
- **THEN** the workflow updates only `edge-cuda12.8.1` to that verified image
- **AND** it does not update the stable `latest-cuda12.8.1` alias or publish a SHA tag.

#### Scenario: Stable release image is published

- **WHEN** verified tag `v0.2.0` is pushed with CUDA `12.8.1` and is the newest stable tag integrated into `main`
- **THEN** the workflow prepares the shared package versions from the existing tag before building
- **AND** it publishes `0.2.0-cuda12.8.1` and `latest-cuda12.8.1` for the same verified image
- **AND** it does not update the main-tracking alias or publish release-series or SHA tags.

#### Scenario: Older stable release is built after a newer tag

- **WHEN** an older stable-tag workflow publishes after a newer stable tag is integrated into `main`
- **THEN** it publishes only its exact-version tag and leaves the stable latest alias unchanged
- **AND** the workflow serializes runs across refs and refreshes integrated tags immediately before publication so concurrent release runs cannot roll the alias backward.

#### Scenario: Branch RC image is published

- **WHEN** a canonical RC tag identifies a trusted branch commit with successful exact-commit repository CI
- **THEN** the workflow prepares its RC package versions, builds and verifies the image, and publishes only its exact RC image tag
- **AND** it leaves both the main edge alias and stable latest alias unchanged.

#### Scenario: Earlier registry tags exist

- **WHEN** the workflow publishes using this tagging policy
- **THEN** it leaves existing registry tags untouched rather than deleting package versions or historical tags.

#### Scenario: User omits the image tag

- **WHEN** a user attempts to pull `ghcr.io/nexufed/nexuml` without an explicit tag
- **THEN** the registry does not silently select an unspecified CUDA environment through a project-managed `latest` alias.

### Requirement: Published image carries source metadata

Each published image SHALL include OCI metadata identifying the source repository, exact source revision, NexuML version or channel, license, and image creation time.

#### Scenario: User inspects a published image

- **WHEN** a user or registry inspects the image metadata
- **THEN** the image can be traced to the exact NexuML source revision and its declared release identity.

### Requirement: Docker Hub mirroring remains disabled

The workflow SHALL include a clearly disabled Docker Hub mirror example naming the required username variable and token secret, but SHALL NOT authenticate to or publish on Docker Hub until maintainers deliberately enable and validate that path.

#### Scenario: Normal container workflow runs

- **WHEN** the container workflow builds or publishes a GHCR image
- **THEN** it makes no Docker Hub authentication request and pushes no Docker Hub tag.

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
