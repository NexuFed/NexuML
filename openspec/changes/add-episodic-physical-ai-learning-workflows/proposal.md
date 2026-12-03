# Proposal: End-to-end episodic Physical AI learning workflows

## Why

Complete a simulation-first robot learning workflow on the existing NexuML architecture, from generating reusable robot experience to training and evaluating real policies. The current branch already has Isaac/TorchRL, independent policy evaluation, local/Ray execution, a frame-level LeRobot source and SO-101 references. The missing end-to-end proof is creation of a reusable multimodal dataset in Isaac, standardized export, offline temporal learning and closed-loop evaluation, plus a matching humanoid path.

## What Changes

- **Data foundation:** add native LeRobot v3 and general-purpose Lance storage/export backends with a LeRobot-compatible Lance profile, optional episode/temporal capabilities, validation and source-aware splits. Retain all existing backends.
- **Experience generation:** record simulated teleoperation, scripted expert, PPO teacher and policy rollouts directly in Isaac Lab/Sim; convert supported HDF5, MCAP, Isaac Capture and LeRobot recordings through existing dataset export. Include sensor replay, Mimic, domain randomization and cheap temporal augmentation; Cosmos Transfer is optional/resource-gated.
- **Learning and policy execution:** complete native ACT, pretrained SmolVLA and lightweight LeWAM integrations through existing compiler, PipelineLayer, NexuSession/Lightning and CompiledPolicy; visual PPO and distillation; verified GR00T and SONIC paths; temporal chunks, processors, packaging and hierarchical execution. Reuse compatible Hugging Face loading components, not inference-only wrappers as trainers.
- **SO-101:** reuse physical-contact task and Arena; deliver state PPO from scratch, camera PPO, visual distillation, ACT, SmolVLA, LeWAM and synthetic dataset recipes in NexuLibrary. Evaluate on shared held-out tasks; include language-conditioned multi-goal manipulation.
- **Unitree G1:** deliver exact 29-body-DoF Isaac locomotion PPO, motion tracking, distillation, simulation teleop, LeRobot/Lance datasets, resource-gated SONIC and GR00T adaptation, and bounded lightweight WAM feasibility. No physical G1 or other robot is required.
- **Qualification:** Isaac Lab-Arena is the primary closed-loop evaluator for manipulation; native Isaac metrics for locomotion/tracking through the same independent evaluator. Qualify actual learning, resume/export/reload, held-out performance, local/Ray and tutorials.

## Capabilities

### New Capabilities
- `physical-ai-episodic-data-backends`: General episodic data and storage.
- `physical-ai-experience-creation`: Simulation and real recording, conversion and augmentation.
- `physical-ai-policy-learning-extension`: Learning, pretrained adapters and execution.
- `so101-physical-ai-learning-references`: SO-101 reusable NexuLibrary examples.
- `g1-simulated-physical-ai-learning-references`: Unitree G1 simulated learning references.
- `physical-ai-arena-qualification-and-tutorials`: Independent evaluation, execution and documentation.

### Modified Capabilities

None directly in this proposal. Extend the existing implementation seams under these new, scoped capability requirements; do not modify existing proposals or canonical specs merely to restate them. Reconcile overlapping evidence and requirements before implementation; this is a standalone delivery plan, not a replacement or cancellation of the broader roadmap.

## Impact

- NexuML: `src/nexuml/data/`, export/loader registry, typed data contracts, compiler/pipeline, training, policy/evaluation and existing CLI/SDK/execution seams; public optional library providers under `library/src/nexuml_library/`.
- NexuLibrary: reusable components under `src/nexulibrary/`, runnable recipes under `configs/robotics/`, following existing SO-101 layout.
- NexuMLTutorial: public standalone library examples and local/Ray walkthroughs.
- Optional upstream dependencies: LeRobot, Lance/LanceDB, Isaac Lab/Sim/Arena/Mimic/Teleop, TorchRL, model-specific packages; pin compatible revisions in consumer lock, no unconditional native stack for classical ML.

## Non-goals

No NexuFL changes, new compiler/trainer/policy hierarchy, proprietary robotics storage engine, mandatory hardware actuation, mandatory MuJoCo, mandatory large WAM or Cosmos training, or broad unrelated roadmap completion. Existing DreamerV3, Diffusion Policy, pi0.5, FastWAM and other obligations remain separate, not prerequisites. No model/data upload, paid compute or large asset download without approval.

## Baselines

- NexuML `feature/nex-212-add-reinforcement-learning` at `846458852a38adbdf108b77cf32d53a6b26f8773`.
- NexuLibrary `cleanup/nex-212-library-configs` at `9fe2db0971286ac255d6fc79b894332d3280ccda`.
- NexuMLTutorial `rg/robotics` at `6879a8565fa18c46b36e0597f8b26219e4664a42`.

Re-audit heads before implementation. At the NexuML baseline, seven earlier robotics changes have been archived and their requirements synchronized; `add-isaac-physical-ai-backend` and `integrate-robotics-stack-and-teleoperation` remain related roadmap changes. Neither their files nor their statuses are changed by this proposal.
