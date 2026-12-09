## MODIFIED Requirements

### Requirement: Tutorial replay uses its declared state policy and renderer

The NexuLibrary vial application SHALL use the shared evaluator with the qualified Newton backend in a fresh process in the primary workspace, from canonical home starts under nominal tutorial settings with the exported state policy. Recording SHALL use a verified headless Newton camera without adding actor inputs or starting Isaac Sim. Unavailable rendering SHALL fail the requested recording without switching backends. The Isaac backend change owns this application's replay qualification.

#### Scenario: A vial policy is evaluated with both media formats
- **WHEN** the documented Newton renderer and bounded recording are selected
- **THEN** one rollout supplies GIF, MP4, native artifacts and configured animated TensorBoard preview with correct terminal-scene identity; logs identify start rows/seeds, task, backend, runtime and renderer, not success inferred from return alone.

#### Scenario: A scalar or GIF-only tutorial replay omits MP4 extras
- **WHEN** only the selected output's prerequisites are installed
- **THEN** scalar evaluation and requested GIF output work without importing an MP4 encoder.

#### Scenario: Recorded Newton replay is cancelled
- **WHEN** cancellation occurs during evaluation, encoding or delivery
- **THEN** cancellation remains visible, native loggers finalize, owned resources close, and incomplete recordings are not published as successful artifacts.
