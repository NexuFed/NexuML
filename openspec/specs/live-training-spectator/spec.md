# live-training-spectator Specification

## Purpose

Allow a user to watch an active training simulation without giving the viewer control over the environment or requiring a site-specific network.

## Requirements

### Requirement: Watching is a launch choice for the training run
Each public CartPole scenario SHALL support headless training by default and optional Viser during training, both locally and on Ray. The viewer SHALL display the live environment generating samples for the selected run; it SHALL NOT start a playback job, an additional simulation or a second stepping loop.

#### Scenario: A user watches a Ray run
- **WHEN** a user selects Viser at launch and connects while training is in progress
- **THEN** the browser shows successive states or frames from one collecting environment on its owning worker, and its training run continues updating the policy.

#### Scenario: A state-only policy runs headless
- **WHEN** no viewer or recording is requested
- **THEN** no spectator listener or spectator rendering is started; sensor observations explicitly required by the actor remain available.

### Requirement: Spectators are private and read-only
The training spectator SHALL use a private, loopback-bound TCP endpoint reachable through a normal tunnel, without WebRTC, public ingress or a particular VPN. Viewers SHALL NOT change actions, physics, task state, training clocks or policy inputs. Only the selected collecting worker SHALL open the endpoint.

#### Scenario: A viewer connects, disconnects and reconnects
- **WHEN** a user watches through an SSH tunnel or equivalent TCP port forward
- **THEN** the viewer can inspect the run but cannot pause, reset or move simulated bodies; disconnecting neither stops training nor waits for a new client.

#### Scenario: A worker cannot provide read-only viewing
- **WHEN** the installed provider cannot safely serve Viser for the requested run
- **THEN** the launch reports that failure explicitly rather than silently running headless, opening an editable viewer or changing network exposure.

#### Scenario: Run terminates or is cancelled
- **WHEN** the collecting worker exits normally, after failure or on supported cancellation
- **THEN** its spectator resources are closed with the runtime and a later run can reuse the endpoint.
