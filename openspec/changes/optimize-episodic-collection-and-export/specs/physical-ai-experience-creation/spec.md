# Spec Delta

## ADDED Requirements

### Requirement: Bounded capture across compatible native starts
The SO-101 fixed paired-tray collection recipe SHALL reuse a native scene across compatible attempts within a goal, tray side, and split. Each attempt SHALL use its assigned seed, a clean reset and controller state, and the original physical outcome and camera/action timing contracts. Capture buffers and finalized recording blocks SHALL be bounded independently of the total attempt count.

#### Scenario: Both goals are recorded across both tray sides
- **WHEN** a collection requests multiple compatible attempts per goal, tray side, and split
- **THEN** each nonempty group builds its scene once during an uninterrupted run and resets between attempts
- **AND** every attempt retains its intended seed, layout family, instruction, split, camera calibration, command clock, and native outcome, with no samples crossing a reset.

#### Scenario: A recoverable task timeout occurs inside a group
- **WHEN** one scripted attempt reaches its native timeout and the runtime is healthy
- **THEN** the failed attempt remains attributable, supplies no positive imitation labels, and the next planned seed can run with fresh episode state
- **AND** a later capture or export failure leaves already finalized raw blocks usable for offline conversion without replaying the simulator.

### Requirement: Explicit retention of failed attempts
The SO-101 collection and raw-export recipes SHALL offer opt-in retention of finalized failed attempts with valid data, preserving the default selection, original split, and native outcomes. A retained failed demonstration SHALL have no positive imitation targets. Compatible world-model training SHALL be able to use its executed actions and observed future targets when valid.

#### Scenario: An operator enables failure retention
- **WHEN** a collection or raw export contains successful and failed attempts and failure retention is enabled
- **THEN** valid failures appear in the finalized dataset with their original task, split, seed, timestamps, state, actions, and outcome
- **AND** dynamics windows can use valid recorded transitions without crossing a reset or inventing a missing future, while positive imitation windows still require eligible labels.

#### Scenario: Selection excludes an attempt or a required task is empty
- **WHEN** the default selection omits a failed training attempt, an attempted recording is invalid, or the selected task has no exportable data
- **THEN** the workflow reports per-task, per-split attempt, outcome, and retention counts and explains exclusions and finalization status
- **AND** it reports an empty requested group as an error instead of silently publishing a dataset without that task. A group with valid retained failures can be exported for dynamics even if it has no imitation-eligible successes.

#### Scenario: Append changes the retention policy
- **WHEN** an append request uses a different failure-retention policy than its parent snapshot
- **THEN** collection rejects the change before recording and preserves the existing snapshot and pinned training inputs.
