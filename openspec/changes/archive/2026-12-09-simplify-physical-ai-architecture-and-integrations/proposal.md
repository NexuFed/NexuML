# Proposal

## Why

On [PR #15](https://github.com/NexuFed/NexuML/pull/15), the same actor can be executed differently by PPO and by deployment, and two graphs that produce different outputs can have the same dataset local-fit identity. Fix these before `dev` and before NexuFL relies on the handoff; simplify the integrations without discarding the behavior that made the adapters necessary.

## What Changes

- Keep one path from `ScenarioSpec`, registered components and `CompiledPipeline` through `NexuSession`, Lightning, evaluation and export. Preserve keyed TensorDict features; share actor parameter computation across learners, collectors and inference. Keep sampling, action decoding and critic inputs distinct.
- Use the existing `physical-ai` workspace group and generated `uv.lock`. Move installed package identities out of authored scenarios and into run provenance. Keep justified compatibility checks, immutable asset identities and stricter continuation checks.
- Replace custom Gymnasium/Isaac, Viser and Ray code **only where a comparison on the resolved stack passes**. Keep independent placement, terminal-state correctness, private read-only viewing and owned cleanup. A failed comparison retains the smallest working adapter.
- Make optional robotics data adapters responsible for their own native readers and writers. Remove the core import of private library code; use the existing export registry. Preserve LeRobot policies and the existing general data formats.
- **BREAKING for branch-era manifests:** use one numeric local-fit contract with ordered graph identity, exact base state and mode-specific accounting. Preserve dataset-only fits. Regenerate ambiguous manifests from trusted inputs; never silently equate old and new hashes.
- Make task-independent policy evaluation names canonical. Remove fixed-value knobs and branch aliases only after migrating known consumers. Replace archive/count assertions with behavior tests and use one architecture guide linked from short, runnable how-tos.

## Capabilities

### New Capabilities

None. This change uses existing extension points.

### Modified Capabilities

- `reinforcement-learning-components`: preserve keyed features and share neural execution.
- `reinforcement-learning-training`, `scheduled-policy-evaluation`, `policy-evaluation-media`, `policy-package-evaluation`: distinguish algorithm batching, policy evaluation settings and RL scheduling; correct public override paths.
- `torchrl-multi-agent-learning`: retain masked numerical behavior without exposing unsupported normalization options.
- `library-discovery`: optional robotics formats use installed adapters through public data interfaces.
- `heterogeneous-local-learning-handoff`: one ordered, numeric shared-model contract for dataset and interactive fits.
- `reinforcement-learning-library`, `isaaclab-runtime`: separate optional installation, lock resolution, backend qualification and runtime provenance.
- `isaaclab-rollout-collection`, `isaaclab-reference-workflows`, `so101-simulation-reference`, `isaaclab-policy-replay`: qualify PhysX and Newton as distinct native backends without mandating two Python installations.
- `native-isaac-task-configuration`, `read-only-isaac-visualization`: replace campaign-specific procedures with resource ownership and read-only viewer behavior.
- `physical-ai-workflow-acceptance`: discover current recipes; preserve release evidence without coupling ordinary tests to a historical inventory.

## Impact

Targets the core compiler/policy, training, data and execution modules; maintained library algorithms and environments; packaging, docs and tests. Known application recipes and tutorial examples need compatibility checks. The [design](design.md) separates verified findings from proposed replacements and explains how this intersects the four active changes. No new algorithm, simulator, storage engine or federation service is proposed.

SO-101 application recipes, assets and reset data belong to NexuLibrary. This change verifies the shared interfaces with available cases; porting and qualifying the vial-placement application remains in `add-isaac-physical-ai-backend`.
