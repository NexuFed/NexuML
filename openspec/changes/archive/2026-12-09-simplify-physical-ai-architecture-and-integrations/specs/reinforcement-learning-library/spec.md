## MODIFIED Requirements

### Requirement: Reinforcement dependencies are layered

Root and library reinforcement extras SHALL expose compatible TorchRL/Gymnasium without requiring heavy simulators. Metadata SHALL state necessary compatibility constraints; the generated workspace `uv.lock` SHALL own exact Python resolutions and Git revisions. The primary `physical-ai` group SHALL compose the compatible robotics stack without making it a base distribution requirement.

#### Scenario: User installs the reinforcement extra
- **WHEN** installing `nexuml[reinforcement]` or `nexuml-library[reinforcement]`
- **THEN** compatible RL primitives are available while MuJoCo, ROS 2/Gazebo, Isaac and CARLA remain separately enabled.

#### Scenario: A compatibility exception is retained
- **WHEN** a dependency restriction, scoped override or private-API release guard is necessary
- **THEN** its owner records the specific conflict, vulnerability or incompatible behavior, affected selection, reproducing check and removal condition. An available version outside the tested lock is not presumed qualified.
