# Spec Delta

## MODIFIED Requirements

### Requirement: Template and remote input ownership
Job execution SHALL preserve infrastructure-owned images, scheduling policy, storage mounts, service accounts and cleanup settings. Only explicitly supported launch substitutions and reviewed resource bindings SHALL be modified. Preflight SHALL identify how the exact worker configuration, code, dependencies, data and outputs are made available remotely. Template-backed launches SHALL NOT assume local paths, install packages, upload the whole working directory or rewrite infrastructure policy. SDK Jobs SHALL stage only explicitly scoped inputs and use the selected job-owned environment.

#### Scenario: Launch applies resource overrides
- **WHEN** a user changes a supported worker count or resource field
- **THEN** the reviewed manifest changes only the declared target fields while unrelated template fields remain unchanged

#### Scenario: Required remote configuration handoff is missing
- **WHEN** the selected template cannot receive the frozen worker configuration or references unresolved remote inputs
- **THEN** preflight reports the missing setup and no remote resource is created

#### Scenario: Trusted scenario has sibling inputs
- **WHEN** a user submits a trusted scenario with scoped sibling task code and an initial-weights asset
- **THEN** those inputs retain their relative layout for every consuming worker; undeclared files, credentials, the checkout and external symlink targets are not bundled. Existing worker-only checkpoint and data paths stay remote references.

## ADDED Requirements

### Requirement: SDK submission preserves the requested learner topology
Submitting through the Ray Jobs SDK SHALL start the ordinary training entrypoint once and preserve the selected single-process or distributed Ray Train topology, resources and worker environment. The driver SHALL NOT recursively submit a job, replace a distributed learner with local execution or dispatch into the test suite.

#### Scenario: Two learners are requested
- **WHEN** a scenario requiring sibling inputs requests two distributed learners through SDK Jobs
- **THEN** one submission starts two distinct ranks with the requested resources, a shared training result and at most one spectator on the designated sampling worker.

#### Scenario: Workers cannot be placed
- **WHEN** the requested topology is unsupported or lacks the requested capacity
- **THEN** the run reports the incompatibility or native pending state without reducing the worker count or running on the submitter.

#### Scenario: Stock worker image
- **WHEN** a public recipe is submitted to stock Ray workers without the repositories mounted
- **THEN** the selected project profile is available in the job-owned Python environment on the driver and participating workers without modifying base interpreters, worker startup or the submitter.
