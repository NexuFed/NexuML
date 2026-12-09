## MODIFIED Requirements

### Requirement: TL3 Masks and normalization preserve valid targets

IPPO/MAPPO SHALL use unnormalized advantages, unaveraged GAE and no value normalization in the supported layout. Unsupported alternatives SHALL NOT be advertised as configurable. Group masks SHALL exclude inactive/padded samples without repurposing `shifted_valid`; real termination/truncation boundaries SHALL remain intact.

#### Scenario: Inactive unused reward and target values change
- **WHEN** invalid finite suffix entries change without changing valid physical critic state
- **THEN** valid advantages, targets and gradients agree; true termination prevents bootstrap and time limits bootstrap from final observations.

#### Scenario: A generic mask is proposed as shifted validity
- **WHEN** testing the true-terminal counterexample
- **THEN** the estimator uses real episode boundaries, with a separate loss mask for invalid group entries.

#### Scenario: Unqualified normalization is requested
- **WHEN** a caller requests unsupported normalization
- **THEN** validation rejects it without silently accepting or ignoring the value. Migration of an identified old artifact may discard only its equivalent fixed defaults.
