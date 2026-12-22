# physical-ai-policy-learning-extension Specification

## Purpose

Train, adapt and deploy compatible Physical AI policies through the shared NexuML lifecycle, with portable artifacts and independent evaluation under the [D9 qualification protocol](../../changes/archive/2026-12-22-add-episodic-physical-ai-learning-workflows/design.md#d9-what-counts-as-a-working-scenario).

## Requirements

### Requirement: Each required policy family demonstrates competence
Each named reference in design D9 SHALL pass its assigned closed-loop outcomes with its own trained, exported and independently reloaded weights. Functional training, continuation and export remain necessary but insufficient.

#### Scenario: A model family misses its assigned task
- **WHEN** one learner passes but another required family misses a seed, goal or robustness minimum
- **THEN** retain the passing result without transferring credit to the failing family or closing overall qualification.

#### Scenario: World prediction and control are both required
- **WHEN** scratch LeWAM or adapted Cosmo is submitted for qualification
- **THEN** that model must pass both learned control and the matched, action-dependent forecast comparisons in D9 before downstream planning; neither decreasing loss nor another model's forecast counts.

### Requirement: Preserve existing lifecycle and upstream mathematics
NexuML SHALL reuse ScenarioSpec, compiler, CompiledPipeline, NexuSession/Lightning, TorchRL algorithms and independent evaluation. Model-family components SHALL reuse maintained upstream network, processor and loss APIs; one owner per optimizer/checkpoint/distributed lifecycle. Native RSL-RL/LeRobot/SONIC runners may provide reference baselines; an upstream-only run SHALL NOT count as NexuML integration. Classical ML and current RL behavior SHALL remain intact.

#### Scenario: Preserve existing lifecycle and upstream mathematics is exercised
- **WHEN** A native ACT or SmolVLA loss is executed in a configured NexuML session
- **THEN** real gradients and updates occur, optimization/checkpointing are owned by the existing lifecycle, and a simulator is not imported for offline fitting.

### Requirement: Pretrained Hugging Face model layer reuse
NexuLibrary SHALL audit and reuse PreTrainedModel and typed PipelineLayer/nn_module for compatible backbones and loading. ACT, SmolVLA, LeWAM and Cosmo Small WAM SHALL use thin typed adapters for native loaders, multimodal processors, differentiable losses and action inference. Pin model, code and processor revisions and record licenses. New paths SHALL support local caches, offline operation and explicit remote-code opt-in.

#### Scenario: Pretrained Hugging Face model layer reuse is exercised
- **WHEN** A locally cached SmolVLA or Cosmo checkpoint is selected
- **THEN** native reference processor and action/loss parity are measured, trainable parameters receive gradients, and no unsupported AutoModel coercion, single-tensor or inference-only pipeline conversion, unconditional remote-code execution or implicit upload occurs.

### Requirement: Offline model learning and parameter-efficient adaptation
ACT, native Diffusion Policy, pretrained SmolVLA, lightweight LeWAM and pretrained Cosmo SHALL train in existing data/session abstractions with train-only normalization, masked targets, explicit trainable scope, resume and seed control. New GR00T and SONIC integration/training is deferred. PEFT/LoRA SHALL be used only where maintained and measured. Optional VLA RL SHALL use a valid head-specific objective rather than fabricated Gaussian likelihoods.

#### Scenario: Offline model learning and parameter-efficient adaptation is exercised
- **WHEN** The same synthetic dataset is selected for ACT, SmolVLA, LeWAM and Cosmo
- **THEN** each consumes its native required fields and losses, changes trainable parameters, resumes, and reloads a complete policy in the unified environment without starting the simulator for offline training/inference.

### Requirement: Visual reinforcement learning and online distillation
Existing TorchRL PPO and actor/critic components SHALL support state-only teachers, camera/proprioceptive actors, asymmetric critics and teacher-student/DAgger-style distillation using maintained components. Privileged simulation state SHALL NOT enter deployed visual actors; GPU-native rollouts and explicit placement SHALL be preserved.

#### Scenario: Visual reinforcement learning and online distillation is exercised
- **WHEN** A visual student is evaluated with object ground truth inaccessible and a separate camera PPO policy starts without teacher initialization
- **THEN** both perform real learning and report independent held-out performance, actual observations and training budgets; a supervised student is not relabeled PPO.

### Requirement: Policy packaging and temporal execution
CompiledPolicy SHALL support required processors/tokenization, action chunks, replan stride, action adapters, validity masks, per-environment state/reset and normalization through existing contracts. Packages SHALL retain exact model/processor/action identities and separate portable inference from private learner state. Test deterministic or seeded stochastic sequence parity, reset and compatibility failures.

#### Scenario: Policy packaging and temporal execution is exercised
- **WHEN** A trained ACT, SmolVLA, LeWAM or Cosmo package is loaded in a fresh process
- **THEN** its processor/action output matches reference within declared tolerances, pending chunks never cross resets and no learner or simulator is constructed for recorded-input inference.

### Requirement: Hierarchical and asynchronous execution
Existing policy/execution seams SHALL compose high-level policy outputs with qualified low-level controllers using explicit target semantics, rates, buffering, independent device placement, stale-output checks, reset, cancellation and action validation. G1 balance and actuator control SHALL remain owned by the qualified whole-body controller. Ordinary synchronous and dataset-only pipelines SHALL not acquire mandatory async complexity.

#### Scenario: Hierarchical and asynchronous execution is exercised
- **WHEN** A compatible G1 WAM requests a motion reference while the low-level controller executes at a higher frequency
- **THEN** the command contract and timing are validated, controller deadlines and latency tails are measured, reset clears pending actions and incompatible hand/joint or motion-token contracts fail before execution.

### Requirement: One upgradeable shared Physical AI runtime
NexuML SHALL use one uv-managed environment and uv.lock for Isaac Lab/Sim/Arena, TorchRL, LeRobot/Lance, ACT, SmolVLA, LeWAM and Cosmo on local and Ray. Root/library pyproject.toml SHALL contain justified ranges and documented scoped overrides; exact resolutions belong in uv.lock. Robotics dependencies SHALL stay optional for other installs.

#### Scenario: The combined dependency environment is created
- **WHEN** The existing workspace is resolved and installed with the selected common dependency versions
- **AND** uv resolves common NumPy, OpenCV, LeRobot, Transformers and Torch/CUDA/video dependencies, with justified compatibility/security ranges, platform/index choices and minimal upstreamable fixes
- **AND** a scoped consumer override selects LeRobot-compatible Filelock in place of Isaac Sim's `filelock==3.25.2`
- **THEN** uv.lock records exact resolutions, normal uv sync and future upgrade commands are documented, the same interpreter and dependencies support native Kit startup/render/physics/reset/shutdown, Filelock contention and cache checks, video decoding, real model updates, export/reload and independent Arena evaluation without launching Isaac during offline fit.
- **AND** separate jobs or processes use the same dependency environment rather than separate simulator, offline or model environments or incompatible model servers

#### Scenario: A compatibility exception cannot pass native tests
- **WHEN** The Filelock override or another dependency selection fails runtime qualification
- **THEN** failure and original/replacement constraints are documented, the affected gate stays open, and no hidden runtime, blanket dependency bypass or unqualified compatibility claim is accepted. New GR00T/SONIC and incompatible optional models are deferred.

### Requirement: Native video-backed staged WAM calibration and training
LeWAM SHALL reuse native VAE training, posterior-mean Welford calibration and joint world/action objectives through existing data, processor, session and artifact seams. The shared LeRobot API and video-backed LeRobot/Lance frames SHALL be supported by a minimal reviewed compatibility patch.

#### Scenario: Existing simulated video recordings are selected for LeWAM
- **WHEN** A native trained VAE is calibrated using existing dataset loaders
- **AND** calibration uses explicit training episode IDs and native camera transforms, preserving buffers, counts, variance validation and model/dataset/processor lineage
- **THEN** image-backed reference and both supported video-backed storage paths have verified calibration parity within declared tolerances, no held-out frames are used, native joint loss updates parameters, a full checkpoint resumes and a complete exported policy reloads with seeded action and future-observation parity.
- **AND** each stage resumes with required optimizer, EMA, scheduler, RNG and stage state, and inference carries VAE, statistics, sampler, action decoder and temporal state without permanent image extraction, manual calibration repair or a separate WAM trainer

### Requirement: Native pretrained Cosmo model adaptation
Cosmo Small WAM SHALL use maintained PyTorch VAE/WAMDiT/DDIM, native masked frame/state/action objectives and EMA, compatible instruction embeddings and optional DINO in the shared environment. Use approved source/model/processor identities and the existing LeRobot/Lance views without mandatory NPZ export, physical input or unrelated application dependencies.

#### Scenario: A published Cosmo checkpoint is fine-tuned on simulated SO-101 video
- **WHEN** Native checkpoint config, camera, language, state and action mappings are validated
- **AND** the data view preserves T/T+1 alignment, missing terminal target masks, wrist preprocessing, timestamps and relative action semantics; any latent cache is bounded and keyed by dataset/split/camera/encoder/transform identity
- **THEN** real trainable updates occur, the new full checkpoint resumes, exported policy reproduces native sampled predictions, and relative targets convert to qualified absolute commands using current measured state and explicit units/joint ordering/gripper/timing with bounds validation; mismatched or unsupported mappings reject.
- **AND** published weights, including EMA-only inference artifacts, are identified as initialization; actual resume uses full NexuML training state

### Requirement: Native off-policy RL within the existing lifecycle
NexuML SHALL provide generic TorchRL TD3 and SAC through the existing learner/session and policy lifecycle, reusing native objectives, target/exploration primitives and bounded replay. Use NexuFL's TD3 reference only as guidance, without federated grouping or dependency. Preserve on-policy PPO semantics and export the actor independently of learner state.

#### Scenario: A continuous robot policy learns via TD3 and SAC
- **WHEN** Native simulation generates bounded transitions
- **THEN** replay retains valid transitions across collection batches, delayed TD3 actor/target updates or native SAC entropy/target updates and real learning are verified, resume and exported actor parity hold, and no server/client groups or fresh-only PPO batch imitation of replay are present.
- **AND** retain terminal observations and distinguish termination from truncation. Verify replay placement, warm-up, sampling, update ratio, seeded exploration, twin critics and target updates.
- **AND** restore checkpoint, optimizer and replay state or declare a non-exact restart policy.

### Requirement: Runtime instruction, structured input and artifact portability
Policy contracts SHALL preserve structured observations until model transforms and pass runtime task context to native language processors during training, evaluation, play and collection. Use dataset manifests, worker devices and the existing export lifecycle. Packages SHALL support runtime instructions and caller-owned per-environment history, chunks and resets without training data or a private learner at inference.

#### Scenario: One VLA package executes two tasks
- **WHEN** The same exported SmolVLA weights receive two supported instructions in comparable scenes
- **THEN** native processor tokens and context reflect each instruction, reset clears stale chunks/history, actual matching task success is evaluated, and no repackaging, fixed data IDs, or hardcoded device is necessary.

### Requirement: Quality-gated WAM and corrective learning
Scratch LeWAM and pretrained Cosmo SHALL demonstrate control and useful action-conditioned forecasts before planning. Further work requires passed quality gates, native objective/controller support and approved resources. Never fabricate likelihoods for flow or diffusion chunks.

#### Scenario: A qualified model supports further experiments
- **WHEN** the required resources and native interfaces are available
- **THEN** investigate applicable native RTC or action-only inference retaining future prediction during training, model-based control, DAgger, HIL-SERL-style intervention/SAC and residual RL over frozen policies.

#### Scenario: A capable base policy is selected for post-training
- **WHEN** The policy collects new experience and corrective supervision or a bounded residual is trained
- **THEN** base and learned parameter scopes, proposed/executed/corrective action semantics, valid objective, eligible data and independent improvement/recovery outcomes are recorded; benchmark data are excluded and no new training framework or physical actuation is required.
