## ADDED Requirements

### Requirement: Interchangeable pretrained multimodal features
The private reference policy SHALL compose a pretrained observation and language representation with temporal processing and an action expert through ordinary named pipeline layers. A compatible change of pretrained backbone SHALL require only scenario selection of the model, processor and appropriate projection.

#### Scenario: Exercise two real pretrained models
- **WHEN** each model is independently selected for the same recording, objective and robot
- **THEN** each uses verified pretrained weights, receives both camera streams and actual instruction tokens, fits and reloads a standalone actor through the same lifecycle
- **AND** controlled image and text changes reach the conditioning features and action outputs under matched noise, without a task-ID shortcut or training targets

#### Scenario: A backbone or checkpoint is incompatible
- **WHEN** requested features, preprocessing, dimensions, timing or checkpoint semantics do not match
- **THEN** the system rejects the combination before training or state mutation with the offending contract and never silently substitutes random weights or drops the instruction

### Requirement: Causal world and action learning
A local scenario SHALL support separate and joint learning of action chunks and action-conditioned future latents from a shared causal representation. Each active loss SHALL train its intended components and report the valid counts and weights used.

#### Scenario: Verify causal separation
- **WHEN** future targets, teacher actions or privileged metadata change while the permitted history, instruction and inference noise remain fixed
- **THEN** deployed actions remain identical, and the forecast depends on the specified candidate actions without reading their observed outcomes
- **AND** padded or unavailable targets contribute no gradient and a batch with no eligible objective cannot advance optimization

#### Scenario: Train and deploy the joint policy
- **WHEN** matched action-only and joint fits start from common weights
- **THEN** the joint world loss updates the representation consumed by control and the action-only run has no world gradient
- **AND** each actor can replan and reset from live observations without a future encoder, recorded trajectory, simulator state or teacher

### Requirement: Independent foundation and embodiment transfer
A local policy SHALL expose disjoint, inspectable shared and embodiment-specific parameter selections with explicit compatibility and separate local state. Their meaning SHALL persist across training phases, checkpoint reload and selective export.

#### Scenario: Transfer across two physical interfaces
- **WHEN** a second embodiment receives only compatible foundation weights
- **THEN** shared tensors match exactly and the receiving state encoder, action projections, expert, calibration and normalization retain their own values
- **AND** a local update on either embodiment changes its selected expert and shared trainable weights without modifying the other expert

#### Scenario: Reject accidental cross-robot loading
- **WHEN** a selection includes an incompatible expert, reordered joints, conflicting tied weights, missing tensors or a semantically different encoder of matching width
- **THEN** loading fails before any partial mutation
- **AND** same-contract weight transfer succeeds without exporting recordings, optimizer state, sampler state, site calibration or credentials

### Requirement: Fine-tune a pretrained world-action policy
A separate private scenario SHALL support native adaptation of a checkpoint containing both learned world dynamics and an action policy. It SHALL preserve the upstream training objective and report exactly which pretrained, newly initialized and frozen components participate.

#### Scenario: Verify real adaptation
- **WHEN** a pretrained world-action policy is fine-tuned on the paired simulation recordings
- **THEN** the run verifies loading the pretrained dynamics and action parameters, demonstrates finite gradients and changed weights in both groups, and confirms frozen parameters remain unchanged
- **AND** a fresh action head, a frozen feature extractor, a dry run or a backbone-only checkpoint cannot satisfy this comparison

#### Scenario: Score the adapted policy
- **WHEN** the fit resumes, exports and runs independently on matching development starts
- **THEN** the reloaded actor preserves the trained weights, native processors, task text and physical command semantics, and reports performance against its pre-fit control
- **AND** missing forecast interfaces are recorded explicitly and cannot establish action-conditioned forecast quality

#### Scenario: Bounded Cosmos3-Edge comparison
- **WHEN** a compatible Edge checkpoint is adapted on the same recording cohort after the primary jobs launch
- **THEN** the comparison identifies the initialization of video and action modules, verifies the native objectives and intended parameter changes, and compares decoded physical commands and live scores before and after adaptation
- **AND** missing assets, unsupported timing or mappings, and insufficient memory leave the affected evidence open without blocking the primary example or satisfying broader Edge qualification

### Requirement: Preserve pretrained action behavior when composing a policy
A motor-preserving NexuWAM variant SHALL reuse compatible pretrained action generation, processing and physical decoding. Model assembly SHALL be independent of the experiment's dataset, task catalog, sampling, training budget and evaluation settings.

#### Scenario: Compose before adding new supervision
- **WHEN** the native and composed variants receive matched observations, instructions and inference noise with the same base or trained checkpoint
- **THEN** native action chunks and decoded commands agree within a declared numerical tolerance, including after any identity-preserving embodiment adapter is added
- **AND** strict parameter selection checks retain established feature, timing and physical compatibility without relying on the paired task catalog

#### Scenario: Accumulate distinct objective support
- **WHEN** action and world targets have unequal valid counts, absent supervision or a partial accumulation window
- **THEN** each weighted objective contributes the gradient of its own mean over eligible elements in the actual optimizer window
- **AND** the world objective can train shared parameters used by the actor without providing observed future targets at inference
