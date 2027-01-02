## ADDED Requirements

### Requirement: Reproducible Isaac scenarios
The scenario collection SHALL support Franka reach, lift, pick-and-place, stack, drawer interaction and Factory peg insertion, gear meshing and nut threading with explicit native or custom semantics.

#### Scenario: Compare a native task
- **WHEN** an operator selects a native reference and seed
- **THEN** the recipe records the resolved controller, timing, observation and action schema, reset, reward, episode limit and upstream success definition
- **AND** altered conditions are reported separately

### Requirement: Online teacher qualification
NexuML SHALL train, resume and evaluate state-based PPO, TD3 and SAC on the four initial Franka tasks and distinguish correctness from measured teacher quality.

#### Scenario: Resume a vectorized run
- **WHEN** training resumes after mixed terminal and time-limit events
- **THEN** the next update uses restored learner state and correct trajectory boundaries, including replay for off-policy learners
- **AND** evaluation reports native success, transitions and resource use independently of training return

### Requirement: Verified demonstration sources
The workflow SHALL support scripted, qualified learned, Mimic, corrective and imported demonstrations through a consistent LeRobot training view.

#### Scenario: Verify a generated episode
- **WHEN** a generated trajectory enters the training set
- **THEN** source, initial condition, observation timing, executed commands and outcome are traceable and representative replay passes documented checks
- **AND** corrective labels are distinguished from failed policy actions

#### Scenario: Protect evaluation independence
- **WHEN** a training view is created
- **THEN** related seed trajectories and layout families cannot straddle training and held-out splits and privileged labels cannot enter visual actor inputs

### Requirement: Matched visual learning and data experiments
The campaign SHALL compare state cloning, ACT, upstream and native SmolVLA, and action-only and joint NexuWAM using compatible controls, then isolate size, diversity and teacher effects.

#### Scenario: Assess a learned actor
- **WHEN** a checkpoint is evaluated
- **THEN** closed-loop results identify the evaluated layouts, seeds, exposure, task stages and uncertainty separately from offline loss and world prediction quality

#### Scenario: Test a data intervention
- **WHEN** a data comparison is reported
- **THEN** the report identifies the changed variable, matched controls, unsupported conditions, and SO-101 transfer evidence or its unresolved dependency

### Requirement: Larger benchmark references
The workflow SHALL support native RoboLab evaluation and G1 Factory recorded training and simulation evaluation with explicit controller and task coverage.

#### Scenario: Evaluate a compatible actor
- **WHEN** a reference or candidate completes a benchmark subset
- **THEN** results identify the policy, tasks, runtime, native scoring and controller and limit conclusions to that subset

#### Scenario: Detect incompatible actions
- **WHEN** action semantics or required observations cannot be mapped faithfully
- **THEN** the workflow identifies the mismatch before scoring and records the blocked comparison

### Requirement: Reproducible operator workflow
The change SHALL preserve existing workflows, support offline training without Isaac and provide a reproducible installed workflow spanning collection, training, resume, export, playback and evaluation.

#### Scenario: Repeat on another worker
- **WHEN** a second machine runs the documented reference with the retained inputs
- **THEN** the operator can verify artifact identities and compare live results against the declared reproduction criteria without requiring federation or hardware actuation

### Requirement: Selective episode-level task switching
The runtime SHALL preserve task identity and episode boundaries for compatible parallel worlds and distinguish native MDP2 switching from scene variation, stage sequencing and grouped execution.

#### Scenario: Only some worlds reset
- **WHEN** one world times out and changes tasks while another continues
- **THEN** the old task retains its terminal observation, reward and success for replay and advantage calculation
- **AND** only reset rows receive fresh history, commands, instructions and applicable normalization

#### Scenario: Demonstrate heterogeneous scenes
- **WHEN** the Franka tabletop reference changes object sets and placement goals
- **THEN** evidence identifies the solver, observed geometry, valid goal, scene reuse and measured costs separately from task switching

### Requirement: Reproducible task scheduling
Online and recorded training SHALL reuse the common task catalog, exclude evaluation-only tasks and support fixed, uniform, weighted, mixed, sequential, curriculum and success-adaptive schedules.

#### Scenario: Continue a mixed-task run
- **WHEN** a checkpoint resumes at a supported boundary
- **THEN** sampler randomness, curriculum state, exposure counters and normalization are restored and any simulator reset is disclosed
- **AND** evaluation results cannot influence the sampler and temporal targets cannot span resets

### Requirement: Isaac benchmark data and evaluation
The workflow SHALL qualify Lightwheel-LIBERO and Lightwheel-RoboCasa demonstrations and evaluate a named RoboLab multi-task panel under separate native and perturbed conditions.

#### Scenario: Import a Lightwheel task
- **WHEN** an available HDF5 robot-task pair is converted
- **THEN** representative replay verifies controller, camera timing, instruction and outcome provenance before training
- **AND** results identify the specific port and supported pairs

### Requirement: Measure transfer and forgetting
Multi-task studies SHALL compare task-conditioned RL and compatible ACT, SmolVLA, LaWAM and NexuWAM policies with declared controls and training budgets.

#### Scenario: Increase task diversity
- **WHEN** task count changes
- **THEN** fixed-total and fixed-per-task studies report separate realized exposures, individual task outcomes, macro and worst-task scores and negative transfer

#### Scenario: Adapt to a held-out task
- **WHEN** the policy receives a bounded set of new demonstrations
- **THEN** the study records pre-adaptation scores, disjoint post-adaptation tests and retention of earlier tasks relative to their prior best
