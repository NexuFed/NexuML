# Learning, pretrained adapters and execution

## ADDED Requirements

### Requirement: Preserve existing lifecycle and upstream mathematics
NexuML SHALL reuse ScenarioSpec, compiler, CompiledPipeline, NexuSession/Lightning, TorchRL algorithms and independent evaluation. Model-family components SHALL reuse maintained upstream network, processor and loss APIs; one owner per optimizer/checkpoint/distributed lifecycle. Native RSL-RL/LeRobot/SONIC runners may provide reference baselines; an upstream-only run SHALL NOT count as NexuML integration. Classical ML and current RL behavior SHALL remain intact.

#### Scenario: Preserve existing lifecycle and upstream mathematics is exercised
- **WHEN** A native ACT or SmolVLA loss is executed in a configured NexuML session
- **THEN** real gradients and updates occur, optimization/checkpointing are owned by the existing lifecycle, and a simulator is not imported for offline fitting.

### Requirement: Pretrained Hugging Face model layer reuse
The existing NexuLibrary PreTrainedModel and typed PipelineLayer/nn_module seams SHALL be audited and reused for compatible Hugging Face Transformers/timm/backbones and loading semantics. Hub distribution SHALL NOT imply Transformers AutoModel compatibility. Complete ACT, SmolVLA, LeWAM and GR00T policies SHALL use thin typed adapters around their maintained native loaders (for example LeRobot from_pretrained), multimodal processors, native differentiable losses and action inference; do not force a single-tensor or inference-only transformers.pipeline interface. Pin model/code/processor revisions and licenses; local caches/offline operation and explicit trusted remote-code opt-in SHALL be supported for new paths.

#### Scenario: Pretrained Hugging Face model layer reuse is exercised
- **WHEN** A locally cached SmolVLA or GR00T checkpoint is selected
- **THEN** native reference processor and action/loss parity are measured, trainable parameters receive gradients, and no unsupported AutoModel coercion, unconditional remote-code execution or implicit upload occurs.

### Requirement: Offline model learning and parameter-efficient adaptation
ACT, pretrained SmolVLA and lightweight LeWAM SHALL support actual training in existing data/session abstractions, including train-only normalization, masked temporal targets, explicit trainable/frozen scope, checkpoint resume and seed control. GR00T and SONIC continued training SHALL use verified compatible model/controller interfaces; PEFT/LoRA only where maintained and measured. VLA RL post-training is optional and SHALL use a valid head-specific objective rather than fabricated Gaussian likelihoods.

#### Scenario: Offline model learning and parameter-efficient adaptation is exercised
- **WHEN** The same synthetic dataset is selected for ACT, SmolVLA and LeWAM
- **THEN** each consumes its native required fields and losses, changes trainable parameters, resumes, and reloads a complete policy without simulator dependencies.

### Requirement: Visual reinforcement learning and online distillation
Existing TorchRL PPO and actor/critic components SHALL support state-only teachers, camera/proprioceptive actors, asymmetric critics and teacher-student/DAgger-style distillation using maintained components. Privileged simulation state SHALL NOT enter deployed visual actors; GPU-native rollouts and explicit placement SHALL be preserved.

#### Scenario: Visual reinforcement learning and online distillation is exercised
- **WHEN** A visual student is evaluated with object ground truth inaccessible and a separate camera PPO policy starts without teacher initialization
- **THEN** both perform real learning and report independent held-out performance, actual observations and training budgets; a supervised student is not relabeled PPO.

### Requirement: Policy packaging and temporal execution
CompiledPolicy SHALL support required processors/tokenization, action chunks, replan stride, action adapters, validity masks, per-environment state/reset and normalization through existing contracts. Packages SHALL retain exact model/processor/action identities and separate portable inference from private learner state. Test deterministic or seeded stochastic sequence parity, reset and compatibility failures.

#### Scenario: Policy packaging and temporal execution is exercised
- **WHEN** A trained ACT, SmolVLA or LeWAM package is loaded in a fresh process
- **THEN** its processor/action output matches reference within declared tolerances, pending chunks never cross resets and no learner or simulator is constructed for recorded-input inference.

### Requirement: Hierarchical and asynchronous execution
Existing policy/execution seams SHALL compose high-level policy outputs with qualified low-level controllers using explicit target semantics, rates, buffering, independent device placement, stale-output checks, reset, cancellation and action validation. G1 balance and actuator control SHALL remain owned by the qualified whole-body controller. Ordinary synchronous and dataset-only pipelines SHALL not acquire mandatory async complexity.

#### Scenario: Hierarchical and asynchronous execution is exercised
- **WHEN** A G1 VLA requests a motion reference while the low-level controller executes at a higher frequency
- **THEN** the command contract and timing are validated, controller deadlines and latency tails are measured, reset clears pending actions and incompatible hand/joint or motion-token contracts fail before execution.
