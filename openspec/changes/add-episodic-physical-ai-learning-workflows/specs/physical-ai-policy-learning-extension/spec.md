# Learning, pretrained adapters and execution

## ADDED Requirements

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
ACT, pretrained SmolVLA, lightweight LeWAM and pretrained Cosmo SHALL train in existing data/session abstractions with train-only normalization, masked targets, explicit trainable scope, resume and seed control. New GR00T and SONIC integration/training is deferred. PEFT/LoRA SHALL be used only where maintained and measured. Optional VLA RL SHALL use a valid head-specific objective rather than fabricated Gaussian likelihoods.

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
NexuML SHALL provide one uv-managed dependency environment and one uv.lock for in-scope Isaac Lab/Sim/Arena, TorchRL, LeRobot/Lance, ACT, SmolVLA, LeWAM and Cosmo, including combined local and Ray qualification. Root/library pyproject.toml SHALL avoid exact dependency pins and artificial constraints; exact resolved package versions belong in uv.lock, with only justified real compatibility/security ranges, platform/index choices and documented narrowly scoped overrides in metadata. A consumer override SHALL select LeRobot-compatible Filelock in place of Isaac Sim's filelock==3.25.2 and verify actual compatibility. Resolve common NumPy, OpenCV, LeRobot, Transformers and Torch/CUDA/video dependencies using uv; minimal upstreamable compatibility fixes are allowed. Non-robotics installs remain optional-dependency independent. Separate jobs/processes MAY use the same dependency environment; separate simulator/offline/model environments or incompatible model servers SHALL NOT satisfy this requirement.

#### Scenario: The combined dependency environment is created
- **WHEN** The existing workspace is resolved and installed with the selected common dependency versions
- **THEN** uv.lock records exact resolutions, normal uv sync and future upgrade commands are documented, the same interpreter and dependencies support native Kit startup/render/physics/reset/shutdown, Filelock contention and cache checks, video decoding, real model updates, export/reload and independent Arena evaluation without launching Isaac during offline fit.

#### Scenario: A compatibility exception cannot pass native tests
- **WHEN** The Filelock override or another dependency selection fails runtime qualification
- **THEN** failure and original/replacement constraints are documented, the affected gate stays open, and no hidden runtime, blanket dependency bypass or unqualified compatibility claim is accepted. New GR00T/SONIC and incompatible optional models are deferred.

### Requirement: Native video-backed staged WAM calibration and training
LeWAM SHALL reuse native VAE training, posterior-mean Welford calibration and joint world/action objectives through existing data, processor, session and artifact seams. Support a reviewed minimal compatibility patch for selected LeRobot API and video-backed frames from LeRobot/Lance; use explicit training episode IDs and native camera transforms. Preserve calibration buffers, counts, variance validation, model/dataset/processor lineage and train-only statistics. Each training stage SHALL resume with required optimizer, EMA, scheduler, RNG and state; complete inference SHALL carry VAE, statistics, sampler, action decoder and temporal state. No permanent image extraction, manual calibration state repair, separate WAM trainer or held-out calibration counts as acceptance.

#### Scenario: Existing simulated video recordings are selected for LeWAM
- **WHEN** A native trained VAE is calibrated using existing dataset loaders
- **THEN** image-backed reference and both supported video-backed storage paths have verified calibration parity within declared tolerances, no held-out frames are used, native joint loss updates parameters, a full checkpoint resumes and a complete exported policy reloads with seeded action and future-observation parity.

### Requirement: Native pretrained Cosmo model adaptation
Cosmo Small WAM SHALL use maintained PyTorch VAE/WAMDiT/DDIM, native masked frame/state/action objectives and EMA, compatible instruction embeddings and optional DINO in the shared environment, with approved source/model/processor identities. Use compatible published checkpoint initialization (including EMA-only inference artifacts), not false resume; save full NexuML training state for actual resume. Use existing LeRobot/Lance temporal views, not mandatory NPZ export, and preserve T/T+1 observation alignment, missing terminal target masks, wrist-camera preprocessing, timestamps and relative action semantics. If latent caching is used it SHALL be bounded and keyed by dataset/split/camera/encoder/transform identity. No physical device or unrelated standalone application dependencies required.

#### Scenario: A published Cosmo checkpoint is fine-tuned on simulated SO-101 video
- **WHEN** Native checkpoint config, camera, language, state and action mappings are validated
- **THEN** real trainable updates occur, the new full checkpoint resumes, exported policy reproduces native sampled predictions, and relative targets convert to qualified absolute commands using current measured state and explicit units/joint ordering/gripper/timing with bounds validation; mismatched or unsupported mappings reject.
