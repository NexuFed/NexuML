## MODIFIED Requirements

### Requirement: Development-container workflows are executable without a worker image

Documentation SHALL show the primary locked workspace setup, editable installation and interpreter selection in the existing NVIDIA DevContainer. Native probes, train, checkpoint/resume, export, scalar/recorded replay and artifact inspection SHALL use that interpreter and the selected native backend, without user source edits, worker-specific paths or a second container.

#### Scenario: A developer follows the documented workflow
- **WHEN** the developer prepares the documented prerequisites and runs the example
- **THEN** it produces the stated NexuML artifacts, metrics and media. Repeating setup reuses the lock without overwriting unrelated environments, staged work or reset data.

### Requirement: Expanded completion preserves historical evidence without borrowing it

Historical results SHALL retain their original revision, environment, commands and scope. New claims for the primary workspace and its PhysX and Newton references SHALL identify the executed tasks, resolved runtime and outcomes, separating native control, learning updates, learned success and replay. Outstanding prerequisites and unrelated roadmap items remain visible.

#### Scenario: The original integration is complete but the extension is not
- **WHEN** only the original worker-image reference has passed
- **THEN** its evidence remains valid for that revision; the new environment, contact-based vial task and other unexecuted combinations remain unverified.
