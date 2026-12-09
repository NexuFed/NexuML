## MODIFIED Requirements

### Requirement: TorchRL integration is audited against pinned runtime behavior

Each claimed task/backend path in the primary locked environment SHALL have checks against installed behavior: launch order and ownership, batch/device mapping, mutable buffers, partial resets, final versus reset states, numerical GAE, action/log probabilities, on-policy synchronization and cleanup. An upstream guide or another backend's result SHALL NOT establish equivalence.

#### Scenario: A guide example differs from the implemented bridge
- **WHEN** choosing a maintained wrapper instead of the canonical interaction bridge
- **THEN** use the wrapper only if it passes those checks on the target; otherwise retain the working path and identify the gap. A published recurrent or asynchronous example does not qualify those modes.

#### Scenario: The tutorial profile is evaluated for integration correctness
- **WHEN** running the real native batch and selected bridge with no, some or all environments done
- **THEN** terminated, truncated and simultaneous flags, masked resets, final observations, reused buffers and GAE agree with the reference; PhysX results do not qualify Newton or vice versa.
