# portable-rl-scenarios Specification

## Purpose

Let authors compose native tasks and portable policies into readable experiments that use the same training, evaluation and export workflow across simulators.

## Requirements

### Requirement: Stock and custom recipes use the public authoring path
The public library SHALL provide a directly composed, editable PPO scenario for each of the three stock CartPole environments. An author SHALL be able to add a supported custom native task beside a scenario without modifying the framework, adding a private dependency or writing a launch script.

#### Scenario: Stock environments retain their native meaning
- **WHEN** a user selects classic Gymnasium CartPole, Isaac Lab CartPole, or MuJoCo InvertedPendulum
- **THEN** the scenario shows its environment, policy, algorithm and budget in one place; the first has two discrete actions and the latter two use their own continuous controls.

#### Scenario: Previously unknown task
- **WHEN** an author supplies native registration, reset, reward, termination and the observation/action bindings for a new task using a supported provider
- **THEN** ordinary training, export and evaluation work without adding its name to a provider, trainer, evaluator or launcher.

### Requirement: Users can author components in their own library
An author SHALL be able to define a configurable reusable component in one module of an existing user library, import it into multiple scenarios and set its parameters independently. Adding the component SHALL NOT require edits to NexuML core, the public base library, a central catalog or per-component packaging metadata.

#### Scenario: Write once and use twice
- **WHEN** a user defines an observation encoder that infers input width and sets different output widths in two scenarios
- **THEN** both scenarios use the same definition; each resolves its own validated settings and wiring. The library's existing discovery setup is sufficient.

#### Scenario: The component runs outside the author's process
- **WHEN** a scenario using the component runs locally or through ordinary Ray submission with the author's library available to the job
- **THEN** the selected component runs with its configured settings, and a fresh process loading the exported policy reproduces its deterministic output for a fixed input without access to the author's checkout.

### Requirement: Public and private authors use the same workflow
Authoring or editing a task, scenario or component in a private library SHALL require no per-example lockfile, copied source hashes, capture receipts or bespoke launcher. It SHALL use the public extension API and a shared project dependency profile. Artifact and dataset consumers SHALL retain their integrity checks.

#### Scenario: Edit a private task independently of recorded data
- **WHEN** an author edits an SO-101 task or uses a new component in its scenario
- **THEN** the author can run it without recreating a capture record or copying a reference digest into the recipe. A modified weights file or mismatched dataset still fails the applicable check at load time; private code and data remain private.

### Requirement: One declared policy interface with independent runtime verification
Compilation SHALL resolve policy-facing observations and actions once per build and use that description for policy construction and export. The collecting or playback runtime SHALL independently verify the actual interface before using it. Human-readable descriptions SHALL NOT substitute for structured physical semantics.

#### Scenario: Space discovery is needed
- **WHEN** building an actor requires probing an environment whose interface is not explicitly declared
- **THEN** policy and learner construction together require at most one discovery probe, it is closed, and no live simulator is serialized into the scenario.

#### Scenario: Matching dimensions conceal a control change
- **WHEN** live observations have a different joint order, or an action uses a different unit, control mapping or bound
- **THEN** the mismatch identifies the incompatible field and prevents policy control.

#### Scenario: Native control is non-affine
- **WHEN** a task uses a versioned mapping identifier for non-affine controls
- **THEN** the task verifies the native mechanism before control, and a policy without the matching identifier cannot act.

### Requirement: Acting and continuation use distinct compatibility rules
An exported policy SHALL include its inference pipeline, preprocessing and action interpretation and run without the trainer. Evaluation and playback SHALL enforce inference semantics; local and remote resume SHALL additionally enforce checkpoint task, algorithm and rollout compatibility. Spectator settings and explanatory prose SHALL NOT determine compatibility.

#### Scenario: The spectator address changes
- **WHEN** a compatible saved policy is played or its training checkpoint resumed with a different spectator port
- **THEN** that change alone neither invalidates the package nor prevents local or remote continuation.

#### Scenario: The task reward or learner changes
- **WHEN** a reward definition or optimizer meaning changes without changing the policy-facing interface
- **THEN** inference remains possible, but exact training continuation rejects the mismatch; a training checkpoint is not interchangeable with an inference package.

### Requirement: Tasks report outcomes and evaluation aggregates them
The task SHALL own outcome meaning independently of its reward. The evaluator SHALL aggregate validated outcomes without a task-specific metric-name list. Episode scoring settings SHALL have one declaration used by standalone and periodic evaluation; only the timing of periodic evaluation belongs to the training schedule.

#### Scenario: Success coincides with autoreset
- **WHEN** an environment terminates successfully with an author-defined scalar error
- **THEN** evaluation attributes success and error to the ending episode before reset, even if the corresponding reward term is disabled; it does not report the next episode's starting value.

#### Scenario: A task has no success metric
- **WHEN** the task supplies rewards but no success outcome
- **THEN** evaluation reports returns without inventing success from reward or confusing time-limit truncation with success.
