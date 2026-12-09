## MODIFIED Requirements

### Requirement: NC6 Native qualification respects the pinned resource boundary

Native qualification SHALL use the approved workspace lock, selected backend and operator-provided compute, storage and network limits. It SHALL preserve unrelated environments, drivers, containers, jobs and data. A historical campaign's disk threshold or machine address SHALL NOT become a product default. Qualification does not authorize hardware actuation, public listeners, large downloads or unapproved provisioning.

#### Scenario: Required native prerequisites are absent
- **WHEN** an assigned resource limit is reached or graphics, assets or runtime prerequisites are unavailable
- **THEN** stop affected owned work, report the exact blocker, and leave the affected claim unverified. Do not change the host or disturb other work.
