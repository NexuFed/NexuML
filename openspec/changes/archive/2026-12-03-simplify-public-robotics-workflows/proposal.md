# Proposal

## Why

An author should be able to write a task, compose a scenario, and add a reusable component to their own library without knowing how NexuML submits jobs or verifies artifacts. Prove that path with three small tasks and a component used by two scenarios.

## What Changes

- Ship one canonical, readable PPO scenario per backend in public `library/src/nexuml_library`: Gymnasium `CartPole-v1`, Isaac Lab `Isaac-Cartpole`, and Gymnasium's MuJoCo `InvertedPendulum-v5`. Same workflow, different action semantics and policies.
- Let a stock task use one scenario file, and a custom task add its native `task.py`. Resolve the portable policy interface once per build. Keep live contract checks, task-owned outcomes, complete policy export, and distinct inference and training-resume compatibility.
- Show a user writing a configurable observation encoder in one module of their own library and importing it into two scenarios. Use the existing component API and package-level discovery. Apply the same authoring standard to private SO-101: select a shared runtime profile; do not make a task or component author maintain an example lock, copy hashes or reproduce capture records.
- **BREAKING:** consolidate layered recipes and competing evaluation declarations; move named-task behavior out of generic adapters, the evaluator and launch code. Move MuJoCo Humanoid to internal NexuLibrary; keep generic MuJoCo support public. Migrate actual consumers instead of keeping parallel example APIs.
- Train locally or through ordinary Ray Jobs submission, headless by default or watched with read-only Viser on the collecting worker. Ship declared sibling code/assets and preserve requested Ray Train topology. Retire the site script **after** its private two-worker caller works through ordinary submission.
- Reuse project dependency profiles and image refresh automation. Retain cu128; select and GPU-verify the newest compatible cu13 stack for the target RTX. Derive the **private** full Isaac Sim editor/WebRTC and headless-training image from project declarations. No private image or network is a prerequisite for the public examples.
- Teach one tested public path in NexuMLTutorial. Verify three scenarios × two execution targets × two viewing modes. A separate playback run does not count as watching training.

## Capabilities

### New Capabilities

- `portable-rl-scenarios`: stock and custom task composition, reuse of user-authored library components, policy I/O, task outcomes, export and resume across providers.
- `live-training-spectator`: optional read-only access to the actual sampling simulation, locally and remotely.

### Modified Capabilities

- `nexuml-execution-backends`: SDK Jobs carries scoped author inputs and independently preserves the inner learner topology.
- `container-image-distribution`: reuse profile selection and verified-image publication for compatible robotics stacks and a private workstation image.
- `scenario-learning-docs`: a beginner can run a public recipe, then author and reuse a component in their own library, independent of private IP.

## Impact

Changes span the public library, core compiler/trainer/evaluator, Ray Jobs SDK backend, packaging and documentation. NexuMLTutorial consumes public releases; private NexuLibrary recipes and site manifests migrate on their own side of that boundary. Existing OpenSpec changes already cover native correctness, other viewer modes, distributed placement and image refresh. The design identifies the overlaps and the specific requirements that need reconciliation; this proposal does not close those changes.
