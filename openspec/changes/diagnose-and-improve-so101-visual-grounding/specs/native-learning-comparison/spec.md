## ADDED Requirements

### Requirement: Matched SO-101 learner comparisons
Each native and upstream comparison SHALL record the effective training exposure and use the same physical evaluation protocol.

#### Scenario: An upstream reference is installed
- **WHEN** the comparison begins
- **THEN** both runs SHALL compare matched inputs, preprocessing, objective and one update before interpreting training results. Unmatched configurations SHALL be labeled.

#### Scenario: Corrective data are added
- **WHEN** a DAgger student is compared with ordinary IK
- **THEN** the comparison SHALL control initial weights, optimizer exposure and evaluation families and report actual consumed targets, clean retention and recovery.
