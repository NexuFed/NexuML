# Spec: scenario-learning-docs

## Purpose

Canonical architecture and task documentation covering NexuML scenarios, current ScenarioSpec fields, registered recipes, persisted YAML, and trusted Python files without duplicated prerequisite articles.

## Requirements

### Requirement: Scenario Concept Page

The documentation SHALL explain scenarios in an accessible section of the canonical architecture path, with one linked create/run procedure. It SHALL NOT require a separate duplicated scenario learning article before users can run an experiment.

#### Scenario: Beginner asks what a scenario is

- **WHEN** a beginner opens the scenario explanation
- **THEN** it explains that a Python recipe composes data, pipeline, training, evaluation, logging, callbacks, tuning, checkpoint policy, exports, and execution through `ScenarioSpec`

#### Scenario: Beginner sees the lifecycle

- **WHEN** a beginner reads the scenario explanation
- **THEN** it shows how scenario composition leads to resolved configuration, a built pipeline, training/evaluation, and export
- **AND** it identifies the actual CLI commands without suggesting a nonexistent standalone evaluation command

### Requirement: ScenarioSpec Anatomy

The canonical scenario explanation SHALL use implementation-current fields from `ScenarioSpec` and distinguish component configuration from pipeline/data/evaluation routing. Exact field contracts SHALL be linked to reference rather than duplicated into multiple conceptual pages.

#### Scenario: User reads minimal scenario example

- **WHEN** the explanation shows a minimal scenario example
- **THEN** it uses current types and concepts such as `ScenarioSpec`, `DataSpec`, `PipelineSpec`, `LayerSpec`, `TrainingSpec`, and `EvaluationSpec`
- **AND** the example is consistent with the linked runnable create/run guide

#### Scenario: User reads layer explanation

- **WHEN** the explanation introduces a `LayerSpec`
- **THEN** it explains that `component` contains a typed layer definition and `keys_in` / `keys_out` define TensorDict key contracts

### Requirement: Registered Scenario Versus Scenario File

The canonical create/run guide SHALL distinguish registered recipes, resolved YAML, and trusted Python scenario files, including which commands accept each source. It SHALL preserve the trusted-code warning and provenance instructions beside file-execution commands.

#### Scenario: User wants reusable CLI scenario

- **WHEN** a user wants a scenario available by name to `nexuml resolve` and `nexuml train`
- **THEN** the guide explains registered recipes, `@scenario`, and the required installed-library or local-root discovery path

#### Scenario: User wants local experiment file

- **WHEN** a user wants to run a local trusted Python file
- **THEN** the guide explains `--scenario-file` and the implementation-current `scenario() -> ScenarioSpec` loading contract
- **AND** it states that the file executes trusted Python and explains optional provenance capture

#### Scenario: User wants persisted configuration
- **WHEN** a user chooses resolved YAML
- **THEN** the guide explains how to resolve, inspect, build, and train that configuration
- **AND** it does not imply that every CLI command accepts YAML or trusted files interchangeably

### Requirement: Scenario Docs Link To Tasks And Reference

The scenario explanation SHALL link to canonical create/run, trusted-file, library/extension, and generated API reference destinations rather than duplicate their full procedures or route readers through obsolete placeholder articles.

#### Scenario: User needs to implement a scenario

- **WHEN** a user finishes the scenario explanation
- **THEN** they can reach the current create/run procedure, trusted-file guidance, library extension instructions, decorator reference, and generated API
- **AND** older scenario-learning and walkthrough URLs map to the appropriate canonical destination

### Requirement: Beginner robotics walkthrough uses the canonical public recipes
The public library SHALL own the three editable CartPole recipes. NexuMLTutorial SHALL teach one tested path using those recipes, with prerequisites, exact run and viewer commands, expected observations and links to the scenario source. Neither the walkthrough nor public tests SHALL require internal IP, a named cluster, a private network or a per-example dependency lock.

#### Scenario: Newcomer trains CartPole
- **WHEN** a newcomer follows the walkthrough with the documented public installation
- **THEN** they can run a stock scenario, watch the actual training simulation, and select Ray for the same recipe; launch settings are distinct from task and policy settings.

#### Scenario: Newcomer changes the experiment
- **WHEN** the tutorial demonstrates editing a policy or training budget
- **THEN** it shows the small public authoring change, not three copied scenario implementations or a bespoke launcher.

#### Scenario: Newcomer writes their first reusable component
- **WHEN** a reader finishes running CartPole and follows the component-authoring example in NexuMLTutorial
- **THEN** they can write a configurable observation encoder in one module of their own library, import it into two scenarios, and see an output-width setting take effect. The guide distinguishes one-time library setup from the code written for each component and explains when an ordinary PyTorch module needs no custom definition.

### Requirement: Documented training modes correspond to observed behavior
The maintained public CartPole examples SHALL support training through the ordinary entrypoint in all twelve combinations of backend (Gymnasium, Isaac Lab, MuJoCo), target (local, Ray) and mode (headless, live Viser). A support claim SHALL identify an actual completed run in that combination; unsupported or unexecuted combinations SHALL NOT be described as tested.

#### Scenario: A watched cell is checked
- **WHEN** the corresponding training process collects transitions and completes a PPO update
- **THEN** the check also establishes that a browser displayed changing frames or states from that collecting environment during the run, rather than a checkpoint playback, recorded video or second job.

#### Scenario: Simulator probe or another mode succeeded
- **WHEN** only a simulator probe, package import, different execution mode or separate WebRTC playback has been observed
- **THEN** that observation cannot satisfy the missing training cell; engineering results stay separate from the beginner commands.
