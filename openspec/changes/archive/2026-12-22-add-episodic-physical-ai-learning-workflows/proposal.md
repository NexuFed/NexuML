# Proposal: Composable, qualified end-to-end Physical AI learning workflows

## Why

Complete a simulation-first robot learning workflow on the existing NexuML architecture, from generating reusable robot experience to training and evaluating real policies. The current branch already has Isaac/TorchRL, independent policy evaluation, local/Ray execution, a frame-level LeRobot source and SO-101 references. The missing end-to-end proof is creation of a reusable multimodal dataset in Isaac, standardized export, offline temporal learning and closed-loop evaluation, plus a matching humanoid path.

The December 13 architecture review establishes a second, essential gap: most capture/training/export pipelines run, but the recorded vision/VLA/WAM manipulation policies achieved zero placements and the current experiment folder mixes reusable implementations with scenarios. Complete the existing change rather than create an overlapping proposal. Preserve the historical baseline, completed integration evidence and patch provenance; add explicit quality gates, curriculum and composable package layout before further expanding the model catalogue. See [robotics-layout.md](robotics-layout.md) (authoritative exact source/scenario file inventory and migration) and [learning-roadmap.md](learning-roadmap.md) (research-informed workflows, measured baseline, acceptance targets and phased delivery).

## What Changes

- **Current priority — a usable software merge.** Deliver [software and operator readiness](merge-review.md) on NexuML `rg/clean_robotics`, NexuLibrary `cleanup/nex-212-library-configs` and NexuMLTutorial `rg/robotics`. A colleague must be able to train, resume, export, watch and score a policy from a clean checkout. Make scenario choices explicit. Remove robot-specific environment lookups from reusable code. Require green CI, independent review and a private laptop-to-GPU walkthrough before recommending a merge into `dev`.
- **Keep the learning work open.** [Tasks §§14–15](tasks.md#14-software-readiness) govern this merge decision. Existing §§0–13 and D9 govern final delivery alongside them. Pause performance campaigns during readiness work. Only after all readiness work passes may the optional SO-101 pick-and-place example follow. Its outcome cannot substitute for either placement qualification.
- **Consistent operator commands.** Extend the existing scenario CLI with explicit recipe inputs, an operator-named run directory, and optional fetching of approved, pinned prerequisites. Keep capture separate and use `nexuml export-dataset` to convert a declared HDF5 dataset to the chosen LeRobot format before fitting. Prove the same train, resume, export, play and score handoff first on joint PPO and ACT lift, then adopt it across all eight maintained walkthroughs. Keep unsupported research stages and existing qualification outcomes explicit (D11, §16).

- **Working learned scenarios:** deliver a reproducible learned solution for every robot goal in design D9 and a passing named task for every required model family. Demonstrate the exported policy performing the task from unseen starts in Isaac. Require both coverage lists, not every possible model–task combination. Preserve functional milestones, negative results and stronger model-specific requirements. A failed or blocked required outcome keeps this change open.

- **Behavior-preserving NexuLibrary restructuring first:** separate robots, tasks, models, training presets, data generation and evaluation under src/nexulibrary/robotics; organize executable configs by robot/task/method. Migrate every existing workflow and artifact, remove redundant local/Ray/camera/model-specific scripts after parity, retain explicit variants and native contracts. Use existing ScenarioSpec/registries/SDK, no second framework.
- **Task curriculum and qualified experts:** joint reach, Cartesian reach, object reach, pick/lift, tray placement, cube stack (rename old pick_place), language-conditioned/multi-object manipulation; progressively establish robust native teacher policies before large-scale demonstration generation. Keep the existing PhysX reach and Newton stack references distinct.
- **Off-policy RL and conventional IL:** add public TorchRL TD3 using NexuFL's native reference as implementation guidance, bounded replay and existing learner lifecycle; then SAC. Add native LeRobot Diffusion Policy; strengthen ACT, visual PPO and frozen-teacher distillation. Use closed-loop quality and native milestones, not just finite training loss.
- **Unified inspection and execution:** preserve train, play and evaluate as distinct operations. Headless by default; optional live Viser training/playback/collection and native Arena evaluation via consistent runtime opt-in, plus periodic independent offline snapshots and WAM prediction diagnostics. One scenario for local/Ray and viewer variants.
- **Continual improvement and WAM evolution:** runtime language conditioning, shared dataset manifests, native exports, action-conditioned counterfactual quality, then gated RTC/Fast-WAM-style efficiency, model-based control and corrective DAgger, HIL-SERL-style SAC and residual RL. Transfer qualified components to G1 where compatible; keep NexuFL handoff conceptual.

- **One upgradeable Physical AI environment:** one uv-managed workspace, one combined install and one lock for Isaac Sim/Lab/Arena, TorchRL, LeRobot/Lance, ACT, SmolVLA, LeWAM and Cosmo. Use LeRobot-compatible Filelock in place of Isaac's old exact pin through a documented, tested consumer override. Avoid exact Python package pins in pyproject.toml; uv.lock records exact dependency resolutions. Separate jobs/processes in the same environment are allowed; separate model or simulator environments are not a fallback. Defer incompatible optional models.
- **Data foundation:** add native LeRobot v3 and general-purpose Lance storage/export backends with a LeRobot-compatible Lance profile, optional episode/temporal capabilities, validation and source-aware splits. Retain all existing backends.
- **Experience generation:** record simulated teleoperation, scripted expert, PPO teacher and policy rollouts directly in Isaac Lab/Sim; convert supported HDF5, MCAP, Isaac Capture and LeRobot recordings through existing dataset export. Include sensor replay, native AutoData for new synthetic trajectories (retain legacy Mimic import and evidence), domain randomization and cheap temporal augmentation; Cosmos Transfer is optional/resource-gated. Qualify task-space control/subtask annotation, scale diverse successful demonstrations progressively and preserve grouped splits.
- **Learning and policy execution:** complete native ACT, pretrained SmolVLA, LeWAM from scratch and pretrained Cosmo Small WAM fine-tuning through existing compiler, PipelineLayer, NexuSession/Lightning and CompiledPolicy; native video-backed VAE calibration, staged training, EMA, temporal chunks, processors, packaging and action-conditioned evaluation. Retain visual PPO and distillation; reuse compatible Hugging Face loading components and upstream mathematics.
- **SO-101:** reuse physical-contact cube-placement and Arena; deliver state PPO from scratch, camera PPO, visual distillation, ACT, SmolVLA, LeWAM and Cosmo with shared synthetic dataset recipes. Compare actual held-out placements, action-only vs joint objectives and action-conditioned world predictions.
- **Unitree G1:** retain 29-body-DoF Isaac locomotion PPO, motion tracking, distillation, simulated teleop and LeRobot/Lance data. Assess and, if feasible within the shared runtime and approved resources, adapt LeWAM/Cosmo to existing Apple-to-Plate Pink IK/AGILE action/controller contract. Reuse existing GR00T N1.7 evidence as reference only; defer new GR00T (N1.7 adaptation and 2 Turbo) and SONIC integration/training. No physical robot required.
- **Qualification:** Isaac Lab-Arena is the primary closed-loop evaluator for manipulation; native Isaac metrics for locomotion/tracking through the same independent evaluator. Qualify actual learning, resume/export/reload, held-out performance, local/Ray and tutorials.

## Capabilities

### New Capabilities
- `physical-ai-robotics-composition`: Exact NexuLibrary ownership, migration, scenario composition and reusable artifact contracts.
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
- NexuLibrary: reusable components under `src/nexulibrary/`, runnable recipes under `configs/robotics/<robot>/<task>/<method>.py`, following the exact layout/migration in robotics-layout.md.
- NexuMLTutorial: public standalone library examples and local/Ray walkthroughs.
- Optional upstream dependencies: LeRobot, Lance/LanceDB, Isaac Lab/Sim/Arena/AutoData/Teleop (legacy Mimic compatibility), TorchRL, model-specific packages; resolve one combined workspace with uv; exact dependency resolutions in uv.lock only, no unconditional native stack for classical ML; separately record model/source/processor identities and licenses.

## Non-goals

No NexuFL changes, new compiler/trainer/policy hierarchy, proprietary robotics storage engine, mandatory hardware actuation, mandatory MuJoCo, mandatory large WAM or NVIDIA Cosmos training, separate simulator/offline/model environments, new GR00T or SONIC integration/training, or broad unrelated roadmap completion. Cosmo Small WAM is an in-scope lightweight model, not NVIDIA Cosmos Transfer. Native Diffusion Policy is in scope. DreamerV3, pi0.5/X-VLA, larger Fast-WAM/G0.7 models and other foundation integrations remain optional follow-ups, not prerequisites. Implement efficiency/planning/continual-learning stages only after the relevant quality gates; preserve broader roadmap obligations without duplicating them. No model/data upload, paid compute or large asset download without approval.

## Baselines

- NexuML `feature/nex-212-add-reinforcement-learning` at `846458852a38adbdf108b77cf32d53a6b26f8773`.
- NexuLibrary `cleanup/nex-212-library-configs` at `9fe2db0971286ac255d6fc79b894332d3280ccda`.
- NexuMLTutorial `rg/robotics` at `6879a8565fa18c46b36e0597f8b26219e4664a42`.

December 13 review heads: NexuML `dev` at `c186fee1c320d246baad9b0b8d0a41c609ffd01c`, NexuLibrary `cleanup/nex-212-library-configs` at `7e24b4529399000bff3756e27dd4b9ce08d3375d`. Preserve these baselines as historical evidence. Recheck all [working branches](merge-review.md) before implementation. Use NexuML `dev` as the comparison base and keep changes on `rg/clean_robotics`. At the NexuML baseline, seven earlier robotics changes have been archived and their requirements synchronized; `add-isaac-physical-ai-backend` and `integrate-robotics-stack-and-teleoperation` remain related roadmap changes. Neither their files nor their statuses are changed by this proposal.
