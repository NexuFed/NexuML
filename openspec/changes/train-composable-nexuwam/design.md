# Design

## Context

The paired-tray campaign reported 24/80 placements with one SmolVLA export. Changing the instruction often redirected successful trials. Added corrections from one layout yielded 0/8 shifted placements. These are development observations. Reproduce the baseline on the chosen inputs before attributing any gain to a model change.

NexuML `dev` and NexuLibrary `main` contain the composable workflow. The [paired-tray plan](https://github.com/NexuFed/NexuML/tree/9c5c88ed84e82ada1e3c1e0c41748dd8bf6cd15e/openspec/changes/qualify-so101-multitask-smolvla) and private campaign work can be ahead of those bases. Inspect the active checkouts and private artifacts first. Recover missing reusable scene, prompt, Hub and scheduler work narrowly. Never assume a working-tree experiment shipped.

## Goals / Non-Goals

Deliver a small, trainable, pretrained-backed world-action model and a real simulated example that another operator can reproduce. Make the model components usable for later selective training. Keep this change local. No aggregation, client routing, planning from imagined rollouts, real actuation or universal model adapter. [Expansion](../expand-robotics-models-and-embodiments/proposal.md) retains larger model integrations and full robot qualification. [Human corrections](../add-simulated-human-corrections/proposal.md) retains operator interfaces and intervention RL.

## Decisions

### 1. Split work by existing ownership

| Location | Responsibility |
| --- | --- |
| NexuML `src/nexuml/` | Existing collect, run resolution, checkpoint and export paths. Add only missing generic publication and reproducibility behavior. |
| NexuML `library/src/nexuml_library/data/` | LeRobot source, approved Hub resolution, temporal indexing and finalized storage adapters. |
| NexuLibrary `src/nexulibrary/robotics/{data,tasks,robots,evaluation}/` | Physical bindings, generation, eligibility, task controls, forecasts and scoring. |
| NexuLibrary `src/nexulibrary/robotics/models/` | Keep concrete NexuWAM layers and objectives private under `nexuwam/`. Reuse `smolvla/`, `encoders/` and `action_heads/` at their supported interfaces. |
| NexuLibrary `configs/robotics/so101/multi_task/` | Extend existing dataset, SmolVLA and evaluation scenarios. Add one thin `nexuwam.py` with ordinary parameters. |

The author selects compatible components in Python. Use `ScenarioSpec`, `PipelineSpec`, `LayerSpec`, named TensorDict keys, existing layer discovery, `TrainingSpec.loss_keys`, `PolicyHandoffSpec` and standard execution. A private implementation detail stays private even if two private recipes share it. No model switch in the public trainer, duplicate registry, new base hierarchy, parallel CLI, scenario-to-scenario imports or generic wrapper around a single private function. Require a failing generic use case before extending public APIs.

### 2. Agree on a small fixture, then work in parallel

Use two short episodes and a branched correction with front and wrist RGB, measured joints and gripper, text, actions, timestamps, identifiers and validity. Include a truncated end, an unexecuted label and a failed grasp. Provide a second state/action shape and physical contract. Test through ordinary dataset and layer boundaries. Synthetic tensors unblock model work while recording proceeds. They cannot qualify a real integration.

At tick t, the actor receives synchronized history through t and the current instruction. The label chunk starts with the command following that observation. The dynamics target at t+k uses executed commands from t through t+k−1. Check with distinct per-tick values and a one-step replay. Align using actual timestamps, retaining time gaps and padding masks. Never cross resets or branch discontinuities. Bound correction chunks on both ends of each authorized segment. Record control source changes separately from physical discontinuities.

### 3. Extend the collection without rewriting it

Use `nexuml collect --append` as an explicit opt-in. Preserve plain collection, HDF5 input, standalone conversion and existing single-root readers. Stage only new episodes at a unique destination. Finalize ordinary LeRobot v3 parts, invoking the maintained converter for Lance. Reuse the canonical manifest for membership and lineage. A versioned index references complete parts by stable relative identity and digest. Keep original episode IDs scoped to the part. Resolve one logical ordered view through existing dataset composition.

Serialize publication per destination using supported filesystem primitives, check the parent version under the writer guard and atomically replace the small current reference last. Reject unsupported storage guarantees. Readers and resumed runs pin immutable membership, statistics, split groups and source revisions. No global renumbering of existing data, copying old videos or in-place Lance mutation. Old datasets can be read directly or referenced by an explicit new collection without altering them. Default append adds fresh training families and preserves all previous held-outs. Resolve fresh generator seeds from the pinned parent and declared seed stream. Reject an explicitly overlapping selection. Do not silently repeat a recipe's initial test or training seeds.

Hub IDs and canonical dataset URLs use the existing download policy, cache and revision resolution. Verify one published LeRobot source. A DROID-format source needs an explicit embodiment and camera mapping before action supervision. Unmapped actions may be excluded from a compatible visual view. Do not mix Franka commands into SO-101 imitation.

### 4. Separate expert quality from storage

Reuse [the generation plan](../scale-so101-demonstration-generation/design.md) for native AutoData, object-relative annotations, Cartesian conversion and existing Isaac Lab Mimic replay. Qualify new trajectories through the actual controller. Start with IK and sample continuous object positions, tray sides, robot resets, approach paths and timing. Keep calibration, units, jaw convention, asset identity, control rate, parent, layout, episode, teacher, intervention, termination, outcome and generator seeds. Preserve high-quality sensor originals within the retention budget. Use synchronized 20 Hz and the verified front/wrist profile initially. Resolve image resizing in the processor.

Record native synchronized observations, measured and commanded jaw state, executed joint targets, optional velocities and end-effector pose, task text, reward when available and termination versus truncation. Preserve proposed and corrective commands separately. Keep privileged poses and replay state in side metadata.

Use one student rollout path for expert relabeling and actual takeover. Target diverse pre-miss, shifted, slipped and retry states. Verify reset equivalence or replay a prefix when contact restoration drifts. Compare ordinary and targeted additions with equal valid action exposure. For a learned teacher, initialize privileged BC from demonstrations before bounded PPO refinement. Admit its demonstrations only after native qualification and a useful difference from IK. Keep failed dynamics examples usable independently. Never embed privileged state, a retry script or tray-specific branching in the student.

### 5. Compose the private model

| Pipeline computation | Inputs | Outputs |
| --- | --- | --- |
| Pretrained multimodal encoder and projection | Ordered camera history, prompt, masks | Language-conditioned tokens at shared width |
| Embodiment state encoder | Proprioception in the declared physical convention | State tokens |
| Shared causal temporal layers | Multimodal and state tokens | Context used by both losses |
| Shared dynamics predictor | Context, embedded executed action sequence and horizon | Future visual latents per view |
| Conditional flow head | Context, noisy chunk and flow time during fitting, seeded noise during inference | Action loss or executable chunk |

Start with the multimodal path of `lerobot/smolvla_base`. The current `SO101SmolVLAVisualFeatures` pools camera features without language. Retain it for its current users. For the swap test use `HuggingFaceTB/SmolVLM2-256M-Video-Instruct` with its processor and projection. Reuse `HuggingFaceTransformer` or `load_transformer` where native contracts permit. Record exact weights, processor revisions, trainable groups and fresh initialization. SmolVLA provides a robotics reference with an existing private integration. The smaller SmolVLM2 tests feature replacement at low cost within the same model family. Neither choice initializes a pretrained world predictor for NexuWAM. Newly initialized dynamics and action layers require training. A different feature space requires compatible initialization and refitting even when widths agree.

Preserve spatial tokens for grasp alignment. Start with frozen pretrained features and a fixed, detached visual target encoder. Predict future features from the actual embedded commands. Train a shared action transformer with robot-specific state/action projections and a trainable robot-specific residual expert and decoder. Use one conditional flow pipeline layer around the iterative solver so repeated steps reuse one transformer and one expert. Reuse the existing flow path, masks and sampling math where compatible. The current vector head alone cannot implement token attention. Keep temporal context and prediction independently wired. No training target enters deployed inference.

Minimize the weighted sum of valid flow and future losses. Normalize each by its own eligible elements across accumulated microbatches. Share gradients through causal context. Train visual/dynamics, action-only, joint and correction phases through the existing phase mechanism. Pure video can supervise a visual objective only. Warm starts select compatible model weights with fresh optimization. Resume restores the same phase, including randomness and loader position. At runtime `ActionChunkSpec` alone owns stride and reset. The stock controller receives physical targets, never language.

### 6. Keep parameter ownership local and testable

Use existing named selection, strict checkpoint loading and selective weight export. Derive selections from actual module ownership, including nested solver parameters. Check aliases, buffers, shape, dtype, feature identity, action order, units and normalization convention before mutation.

- Shared trainable weights cover the common projection for one compatible backbone, temporal layers, dynamics predictor, action transformer and any enabled backbone adapters.
- Embodiment weights cover state/action encoders, residual expert and decoder for one compatible robot and controller contract.
- Frozen assets are identified by revision and digest. Local normalization, calibration, optimizer, RNG, data and run state stay outside both transferable selections. A standalone actor separately carries its required inference transforms.

The primary path uses the same backbone, feature basis, initial shared weights and normalization contract in every local fit. Backbone swaps are separate compatibility experiments. Never combine unrelated representations by matching tensor shapes.

Exercise two independent SO-101 fits and a bounded second embodiment fit using the existing Franka absolute-IK lift recording. Keep per-robot batches homogeneous. Transfer foundation weights locally and verify unchanged excluded tensors. This checks interoperability only. No distributed dependencies or claims of cross-robot skill transfer.

### 7. Deliver the shortest usable example first

Use existing installed commands. The following is the target interface after implementation. The example defaults select paired red-to-yellow and red-to-purple trials. Preserve old defaults for unrelated invocations. Print resolved per-task budgets, usable paths and actual update limits.

```bash
R=/workspaces/NexuLibrary/configs/robotics/so101/multi_task
D="$WORK/dataset"
RUN="$WORK/joint"
nexuml collect --scenario-file "$R/dataset.py" --output "$D" --episodes 8 --param 'tasks=["red-to-yellow","red-to-purple"]'
nexuml collect --scenario-file "$R/dataset.py" --output "$D" --episodes 8 --param 'tasks=["red-to-yellow","red-to-purple"]' --append
nexuml train --scenario-file "$R/nexuwam.py" --run-dir "$RUN" --param "data_path=$D" --fetch-missing
nexuml train --resume "$RUN"
nexuml export --checkpoint "$RUN/.experiments/checkpoints/last.ckpt" --output "$WORK/policy"
nexuml play "$WORK/policy" --viewer viser --real-time --param task=red-to-yellow
nexuml evaluate "$WORK/policy" --run-dir "$RUN" --device cuda:0 --param suite=development --param tasks=all
```

Use the maintained task spellings if different. Set `WORK` to an empty campaign directory. Retain the current horizon 50 and stride 33 at 20 Hz as a comparison point, with both chosen by the scenario. Verify actual queue timing before any stride comparison. Eight attempts per task are a smoke example only. Test resume after interrupting a checkpointed run. Verify the final commands from a clean install, including a separate full-fit budget and one evaluation invocation covering both goals. No shell helper, hand conversion or required MLflow server.

### 8. Original native WAM lifecycle comparison

Use the [native LaWAM pretraining checkpoint](https://huggingface.co/jialei02/lawam-pretrain-lerobot) with the [LeRobot policy and processors](https://huggingface.co/docs/lerobot/main/en/lawam). This tests adaptation of learned dynamics and action generation together. Its latent world model and flow head make it a closer reference for our design than a visual feature swap. Keep the native model intact behind the existing LeRobot policy layer and ordinary NexuML training, handoff and evaluation paths. One private binding and thin scenario suffice. No public model code, second trainer or claim that this policy shares NexuWAM weights.

Verify the installed dependency and model assets before allocating GPU time. Resolve the base VLM, tokenizer, processors and complete policy locally with explicit download permission. Map the real SO-101 front and wrist roles, temporal history, 20 Hz timestamps, embodiment identity, joint order and gripper semantics. Replace Franka feature metadata and normalization with the SO-101 contract and training statistics. Preserve internal padded widths and distinguish native horizon, padded chunk length and execution stride. Do not copy LIBERO gripper processing or infer robot compatibility from padding.

Use a bounded native fit that updates existing latent world decoder and flow-head weights. Keep unrelated pretrained blocks frozen where supported. Audit the active losses, parameter deltas and a matched upstream update. Compare before and after adaptation on identical live starts. Use the same frozen cohort as §7 of the task list, matching eligible action exposure where feasible. Disclose differences in history, compute, control timing and supervision. Report native predictive diagnostics separately. A latent subgoal prediction does not by itself answer what happens under a specified physical command.

The initial comparison ran after the primary comparisons launched. It established a two-update lifecycle, including weight changes and exact resume. Neither actor placed successfully on the four-parent initialization screen shared with the zero-update SmolVLA, action-only and joint actors. This was an engineering check; the extended native fit is in §12. Full Cosmos3-Edge integration remains in the expansion plan.

### 9. Bound the Cosmos3-Edge comparison

After the primary runs launch, use spare capacity for one private native
Edge adaptation on the same cohort. Compare `nvidia/Cosmos3-Edge` and
`lerobot/Cosmos3-Edge` with the maintained NVIDIA and LeRobot interfaces.
Identify which video and action weights were trained, added or replaced
from checkpoint keys and upstream provenance. Verify camera roles, timing,
physical dimensions, processor, masks and native video and action losses
before fitting. Preserve upstream sampling and decoding. Report any
parameter-efficient adaptation and its actual trainable coverage.

Compare pre-fit and reloaded adapted control on the paired development
starts. Record unavailable outputs and concrete blockers. A new action
module cannot establish adaptation of pretrained action weights. Reuse
the binding and receipts in [expansion](../expand-robotics-models-and-embodiments/tasks.md)
without claiming its full lifecycle or qualification here.

### 10. Simplify the implementation before adding variants

Review complete branch diffs against the original development bases. In NexuLibrary, keep model assembly independent of paired-tray data, catalog, optimization and evaluation. Use ordinary scenario parameters for fit budgets, sampling and optimizer settings. Retain old package and checkpoint loading behavior. Derive transfer groups from module ownership and explicit feature, timing, normalization and physical action contracts. Keep atomic rejection and tests for aliases and omitted local tensors. A compatible new robot should supply its contract, not add a robot-class branch.

Check whether the existing trainer can normalize each objective by its total eligible scalars over the actual optimizer window. Compare against direct weighted gradients, including unequal microbatches, absent supervision and partial windows. Verify supported precision; report unsupported distributed or mixed-precision paths. Extend the public trainer only if a concrete generic fixture proves a missing capability. Reuse episode indices and temporal reads where the semantics agree. Preserve the immutable and legacy reader paths, split ancestry, physical checks and exact resume. Attribute dependency, lint and type failures using identical checks on the original bases and revised heads.

### 11. Diagnose data and control before scaling

Keep the historical 200-episode, 50-family cohort as D0. Audit geometry, repetition, camera visibility and actual decoded/processed frame sequences, stage-relative kinematics, controller units, alignment and masks. Count eligible, selected and consumed anchors separately. Compare the historical fixed subset (S1), one deterministic permutation of the full eligible pool per epoch without replacement (S2), and task-balanced resampling with broader family coverage (S3). Declare S3's balancing interval, family selection, replacement and tail behavior before fitting. Hold optimizer settings and update budgets fixed and report realized valid scalar exposure by goal, including padding and partial epochs. Label comparisons budget-matched unless eligible exposure also agrees within a declared tolerance. Source balance is opt-in. Keep stage labels in diagnostics and research ablations. Resume must reproduce the next ordered sample identities, masks and optimizer update from the original dataset version.

Scale the verified IK teacher first: D1 targets about 200 successes over 100 new counterbalanced layout families, one execution per goal per family. Use the same task and controller contract and preserve existing held-out ancestry. Use a small native pilot to qualify geometry, variation, label suitability and storage before scaling. Add D2 (~500 successes, ~250 layouts) through append only if the earlier results justify it. D3 may mix IK, independently qualified AutoData and successful corrections at comparable supervision (~500 successes or equivalent, at least ~200 families where feasible). Compare sources independently and keep valid failed transitions eligible for dynamics. Vary only diagnosed factors at each step. PPO stays an optional privileged teacher, gated by BC competence and native comparisons.

For native SmolVLA, audit actual pretrained weights, processing, masking, action decoding and training against pinned upstream behavior. Compare existing D0 sampling first, then D1 with matched settings. Diagnose grounding at fixed joints and varied cube positions, grasp and lift errors, and responses to visible 2/5/10/25 mm perturbations where the geometry supports them. Compare strides 4, 8, 16 and 33 with the same actor and starts before changing training. Separate simulator-clock quality, discontinuities and wall-clock tail latency. No scripted student recovery. Limit training to informative milestones, repeat a promising recipe with independent training and sampler seeds, and use selective adaptation only if evidence supports it.

### 12. Adapt pretrained WAMs and test representation quality

Run native LaWAM as the next pretrained training priority after SmolVLA is underway. Verify the supported upstream release and reuse the audited native architecture, processor and objectives. Confirm trainable pretrained world and action groups, the Qwen3-VL revision, native time/frame alignment, padded widths and the continuous SO-101 mapping, using train-only statistics. Establish a real curve with bounded milestones (initially 250/1,000/2,500 updates where realistic) and a zero-update control. Continue by eligible exposure and learning, not by the smoke budget. Report native placement, instruction effects, objective losses, supported forecasts and runtime. Keep Edge late and independent; no adaptation run without a supported SO-101 action contract and memory evidence.

For composed NexuWAM, retain the native SmolVLA action expert and tightly coupled computation where separation changes its math. Establish action and decoded command parity under fixed observations and noise for both base and trained checkpoints before fitting. Test identity-preserving embodiment adaptation only where it serves a measured need. Add causal world supervision that can update shared parameters consumed by the actor. Compare action-only, world-only and joint; test explicit predicted-future conditioning only after those controls. Observed futures never enter the exported actor.

Measure the recoverability of physical changes from ground-truth future features before investing in new predictors. Compare global pooling, spatial patches and bounded alternatives in token compression, prediction residuals or scale. Use disjoint families for independent readout fitting and validation, with measured object state for scoring only. Compare persistence, action-blind, shuffled and opposite applied actions from matched branches. Keep representation adequacy, forecast quality, action sensitivity and control improvement as four independent findings. Retain the D9 350/400 ms criteria unchanged.

### 13. Budget and qualify a usable reference

Use dedicated experiment workers, with observed mount types, scratch and container limits, current occupancy and existing jobs checked before launch. Budget concurrent dataset, cache, environment, checkpoint, export and write-temporary peaks against both storage limits and physical free space. Recheck during collection and training. Use bounded POSIX staging where required and verified archival to one new private SeaweedFS campaign directory. Retain sufficient reproducible evidence, useful checkpoints and representative videos without duplicating old sources or staging on the workstation. Respect the remaining authorized budget and choose the next experiment with a hypothesis, fixed controls, a maximum budget and a stopping decision.

Use the established development floor of 20/40 per tray and a positive lower paired 95% bound against the strongest fixed prompt for seeds 17 and 42 before opening reserved placement. Resample whole layout families with both goals and all controls; reselect the strongest fixed prompt in each draw. Apply the existing D9 manipulation and forecast gates independently. A native pretrained reference can qualify for manipulation while another architecture or the forecast remains open. Keep seed 73 and unseen blue-to-purple reserved. Once a competent actor is available, compare disjoint yellow-only and purple-only local fits with their pooled reference, on both instructions, without aggregation. Verify actual shared updates and local ownership while keeping cross-embodiment transfer claims bounded to tested groups. The human path is installed collect, append, train, resume, export, Viser playback and independent evaluation. Separate the engineering smoke from the demonstrated full training recipe.

## Risks / Trade-offs

- A small dataset can reward memorized motion. Pair identical layouts with different instructions, vary geometry and split by ancestry before expansion.
- An auxiliary loss can improve prediction while hurting control. Compare action-only and joint actors from the same initialization, with the same eligible action samples, optimization budget and evaluation starts.
- Latent accuracy can conceal poor physics. Freeze evaluation-only RGB and object displacement readouts trained on training families and validated separately. Keep forecast qualification open without faithful readouts.
- Large campaigns can fill shared storage. Preflight free space and an explicit cap under `/mnt/seaweedfs/nexuml/runs/smolvla-manipulation/`. Preserve prior runs, pinned dependencies, compact receipts and the best verified candidate. Delete only campaign-owned disposable files after integrity and reference checks.

## Migration Plan

Introduce additive readers and opt-in publication first. Roll back by selecting the previous manifest or unchanged single dataset and existing policy. Keep experimental configurations, traces, weights and failed variants outside Git. Promote only the verified minimal example and reusable, tested components.
