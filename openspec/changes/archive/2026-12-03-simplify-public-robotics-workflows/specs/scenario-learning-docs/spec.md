# Spec Delta

## ADDED Requirements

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
