## MODIFIED Requirements

### Requirement: Upstream vial placement is a separate required reference

The NexuLibrary port of the upstream `IsaacTutorial-Place-Vial-SO101` state task SHALL use ordinary NexuML configuration and training with the explicit Newton MJWarp backend in the primary locked workspace. Native task logic, verified assets, reset data, control timing and physical success rules SHALL be preserved in the application. The distinct PhysX reaching task and existing artifacts SHALL retain their meanings. The Isaac backend change owns vial-specific qualification.

#### Scenario: A user selects the vial-placement scenario
- **WHEN** the installed Newton backend, upstream task and verified assets are available
- **THEN** the normal session, Lightning and TorchRL PPO path trains that contact-based task with its six relative-joint commands; the existing reaching task still commands five arm joints with a fixed gripper.
- **AND** if the tutorial cannot run on the primary stack, its acceptance remains blocked rather than substituting reaching, changing physics or treating a previous profile's result as current proof.
