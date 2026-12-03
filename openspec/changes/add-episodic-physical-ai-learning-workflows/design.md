# Design

## Context

The branch documents one architecture: ScenarioSpec → compiler/CompiledPipeline → NexuSession/Lightning (TorchRL for RL) → CompiledPolicy → independent evaluation/export. Maintain that ownership. Relevant code: `src/nexuml/data/export/backend.py` (ExportBackend registry currently sample-oriented), `runner.py`, `data/exported.py`, `data/dataset.py`, `core/types.py`, `core/policy.py`, `evaluation/policy.py`, `training/reinforcement.py`, and `library/src/nexuml_library/data/lerobot.py`. The current LeRobot source reads individual frames, not histories/action chunks; splits explicitly keep episodes and local RGB video decoding uses upstream APIs. See `docs/src/content/docs/how-to/lerobot-data.mdx` and `docs/src/content/docs/explanation/physical-ai-architecture.mdx`.

NexuLibrary has `src/nexulibrary/robotics/so101/` and four existing example directories (joint reach, pick/place, imitation, Arena). Pick/place uses imitation initialization; the existing Arena suite scores joint reaching. Preserve these and reuse the Arena composition and evaluator for a matching manipulation suite. Tutorial `08_write_a_library_component.md` and `09_cartpole_local_and_ray.md` demonstrate reusable typed components and scenario-owned wiring.

## Goals / Non-goals

Deliver a single reproducible chain: create a dataset in Isaac, export to LeRobot and Lance, train ACT/SmolVLA/LeWAM offline, reload, evaluate in Arena, optionally collect new experiences. Also deliver G1 simulated locomotion, motion tracking, distillation and hierarchical VLA path. Keep framework general, configuration typed, and hardware entirely optional. No FL orchestration changes, automatic physical actuation or additional training framework.

## Decisions

### D1. Separate source, logical representation and storage

- Source adapters decode Isaac native capture/HDF5, MCAP, Isaac Capture and existing datasets. Robot-specific field/topic mapping belongs in NexuLibrary; generic conversion and export belong in NexuML/public library.
- Extend optional capabilities of existing DataSpec/NexuDataset/SuperDataset and ExportBackend registry. Independent samples retain their current API. Support episode/stream identity, timebase, feature-specific windows and masks without forcing robot schema onto all datasets. Resolve precise signatures during the source audit; avoid new parallel data model or config language.
- Export raw ordered episodes (before model-specific transforms); apply explicit mapping/resampling and validation. Extend backend initialization/finalization for native episode/video writers rather than flattening every video frame into a NumPy sample. Preserve atomic publication/failure cleanup and standard upstream metadata.
- LeRobot v3: use native public writer/reader with Parquet and encoded video. Preserve standard layout, codecs and train-only statistics; extended lineage can live in documented sidecars. Keep lossless depth/segmentation where needed. Generic Lance: maintained Lance/LanceDB APIs for tabular/tensor data with explicit schema. Robotics Lance profile: use upstream LeRobot conversion/reader where supported, preserving encoded videos; do not confuse native Lance writes with a read-only upstream LeRobot Lance API. Audit exact version and behavior before implementation. Object storage/SeaweedFS optional qualification, not P0 dependency.
- Model-specific views select time offsets and fields: ACT future actions; SmolVLA image/state/language and actions; LeWAM temporal observations, actions and future observations. Padding and episode boundary masks required. Preserve strings as metadata/native processor inputs until encoded, not unsupported TensorDict tensor coercion. Online PPO uses GPU-resident rollout buffers, not persistent dataset I/O on the hot path.

### D2. Record once, train many

Isaac task → native teleop/scripted/teacher/policy rollout → validated recording → optional replay with cameras → curation/augmentation → existing dataset export → LeRobot or Lance. Allow a local recording handoff from the Isaac runtime to a separate LeRobot consumer so installing LeRobot in the Isaac image is unnecessary. Record camera timestamps, robot state vs commanded/executed actions, task/language, episode termination/outcomes, source/parent identity, calibration, model version, rate/units and optional depth/segmentation/contact/reward. Separate deployable inputs from privileged simulator data. All new datasets default to local-only; no Hub push or automatic data egress.

Use native Isaac recorder and teleoperation interfaces, no custom teleop UI unless explicitly approved. Simulated G1 control must never require physical G1, physical SDK connection or networked actuators. Prefer maintained virtual input devices; if a supported XR device is required and unavailable, document blocked human teleop and run scripted/authorized prerecorded data separately. HDF5 with no images requires compatible replay and verified sensor/time alignment or explicit rejection. MCAP and real-world import can be qualified with approved recordings and fixtures, not a claim of hardware proof.

Cheap augmentation first: native randomization, consistent torchvision/Kornia transforms, deterministic train-only transformations; Mimic generates new trajectories and validates success. Cosmos Transfer optional only with pinned compatible release, approved compute and geometry/time/multiview checks. Do not encode metric depth or segmentation as lossy RGB. Split parent/derivative groups before augmentation; validation/test fixed. Curation allows dynamics training on valid failures but not unconditional imitation of bad actions. Keep benchmark evaluation data isolated from subsequent training.

### D3. Reuse pretrained model components and the existing training owner

NexuLibrary's `src/nexulibrary/layers/model/pretrained.py` has `PreTrainedModel` wrapping timm, Transformers AutoModel/from_pretrained and a single-tensor forward; `HFAudioModel` uses inference mode. Reuse compatible loading/backbone functionality, not these forward paths as-is for full robot policies. A model hosted on Hugging Face is not necessarily a Transformers pipeline. Use native maintained LeRobot policy constructors/loaders and processors for ACT/SmolVLA/LeWAM (plugin when appropriate); GR00T's native interface and SONIC's native controller/training primitives where compatible. Thin typed adapters in the existing PipelineLayer/nn_module/component system SHALL expose native loss and inference methods and explicit key contracts. Avoid a giant generic wrapper, copied architecture or an opaque inference-only HF pipeline. Audit trust_remote_code (the existing wrapper enables it) and require explicit opt-in/revision pinning for new workflows. Never fetch unapproved models.

One optimizer/lifecycle owner: NexuSession/Lightning + existing RL integration. Reuse native differentiable model losses, processor/scheduler and required optimizer configuration; ensure training gradients, mixed precision, trainable scopes, reproducible resume. Upstream runners are comparative baselines, not a second framework. For SONIC audit whether maintained loss/learner pieces fit existing seams; a blocker is preferable to a fake integration. Preserve native source versions and allow supported PEFT; optional VLA RL post-training requires valid head-specific probability/objective. No fabricated Gaussian probability for flow/diffusion policies.

### D4. Extend policy and evaluation seams only as needed

Complete existing CompiledPolicy state, chunks, replan stride, preprocessors and action adapter contracts with explicit per-env reset, batching and deterministic/seeded parity. For G1, compose high-level policy target (joint/WBC reference or motion tokens, verified separately) and qualified whole-body controller at distinct rates with freshness/limits/reset/cancel and measured latency. Native actuator/balance owner remains low-level. Do not make async mandatory for ordinary pipelines. Keep inference export (model/processor/normalization/action semantics/base revision) separate from private training state and recorded data.

Reuse evaluation.policy and Arena adapter. Manipulation is scored in fresh native Isaac Lab-Arena tasks (SO-101 and G1 loco-manipulation) with shared success predicates, fixed seeds/goals/episode budgets and media. For G1 locomotion and motion tracking use native Isaac metrics through the same runner, using Arena adapters only where supported; no invented Arena task. Offline predictive metrics and WAM dynamics metrics complement, not replace closed-loop success. Record evaluation rollouts optionally, but use separate approved collection episodes for retraining. No automatic promotion.

### D5. Reference inventory in NexuLibrary

Use existing `configs/robotics/<scenario>/` convention; names below are proposed, reconcile existing examples without moving them unnecessarily. Keep reusable task/model components under `src/nexulibrary/` and generic upstream adapters public only where appropriate. No core edit needed to register another concrete task.

| Scenario family | Task and model | Status target |
| --- | --- | --- |
| SO-101 existing joint reach / pick-place / imitation / Arena | preserve current reference and pretrained-initialized PPO | regression |
| so101_ppo_state | six-action physical-contact lift/place, separate MLP actor/critic (256/256/128 ELU starting point), state teacher | required from scratch |
| so101_ppo_vision | same task, CNN/ResNet + proprioception actor, optional privileged critic | required |
| so101_distillation | frozen state teacher supervises student on visited states | required |
| so101_dataset | teleop, scripted/IK, teacher rollout, Mimic, augment, HDF5 conversion and export | required |
| so101_act | native ACT from scratch on shared dataset | required |
| so101_smolvla | pretrained SmolVLA adaptation, multi-object instruction task | required |
| so101_lewam | maintained lightweight WAM, action + future prediction | required |
| g1_ppo_locomotion | exact 29-body-DoF G1, native velocity tracking, MLP actor/critic | required |
| g1_motion_tracking | native reference-motion PPO | required |
| g1_distillation | teacher/student, deployable inputs | required |
| g1_dataset / teleop | simulated G1 native WBC/teleop and Mimic capture, both formats | required, human input device gate |
| g1_sonic | compatible maintained whole-body control and continued RL/distillation | resource-gated required |
| g1_vla | real pretrained GR00T adaptation and Arena loco-manipulation with compatible WBC | resource-gated required |
| g1_wam | small WAM feasibility, optional bounded G1 adaptation | experimental |

SO-101: front + wrist RGB where supported, explicit camera mapping, action dimension six; start with common single manipulation task, then language-conditioned multiple targets. 30 Hz is a proposed starting rate, use native task/model rates and preserve time semantics. LeWAM may require a reduced camera view or prediction horizon; explicitly compare only matching protocols and document differences. G1: native 29-DoF body/hand mapping and appropriate action contract, separate locomotion and manipulation. Use native 50 Hz control/200 Hz physics where that task specifies it, not universal constants. Arena's documented G1 loco-manipulation path uses native simulated teleop/Mimic and GR00T with compatible WBC. Verify current version (roadmap prefers N1.7; native Arena reference may be N1.6); no silent checkpoint substitution or mixing SONIC token/joint action spaces. Upstream reference: https://isaac-sim.github.io/IsaacLab-Arena/release/0.4.0/pages/example_workflows/locomanipulation/index.html . LeWAM candidate: https://github.com/lukehollis/lerobot-lewam . Verify both against actual pinned APIs/license/compute.

### D6. Qualification and ownership

NexuML: generic optional data/recorder/source/learning/policy/evaluation/runtime seams, public integrations as appropriate. NexuLibrary: concrete robot task, data mappings, trained model configuration, native integration adapters and runnable scenarios. NexuMLTutorial: public minimal examples, no proprietary dependency. Reuse current Ray Jobs profiles, headless and read-only viewer. Native upstream baselines under matched observations/action/task/seed/budget; state teacher privilege noted. Proposed quality protocol: predeclare budgets and held-out seeds (at least three seeds and 50 goals/episodes per manipulation comparison where practical; smaller smoke separate), success with uncertainty, action/prediction losses, VRAM and throughput, inference p50/p95/p99 and effective control rate; if expensive, justify approved alternate sample count before run. Record failures honestly; do not enforce arbitrary success thresholds without task baseline. Measure actual changes, resume and clean reload on every required trained reference. Resource-gated required stays incomplete if blocked. G1 WAM feasibility report is required; training is conditional.

## Risks / Trade-offs

- Native video decoding can bottleneck GPU training; benchmark and choose backend/cache based on data, not assumptions. Lance-compatible upstream profile may not support native writing.
- Cameras/teleop/controller mismatch and sim replay drift invalidate labels; validate and preserve provenance. Sim-only success is not real-world readiness.
- Dependencies and VRAM for GR00T, SONIC, Cosmos may exceed available resources. Keep one compatible consumer profile where possible, isolated process only if justified; no hidden environment per algorithm, dependency overrides without review or mandatory robotics imports.
- VLA/WAM adapters may need new processor/loss seams. Extend narrowly and test regressions; no duplicate model implementations.
- OpenSpec overlap: the current umbrella and teleop roadmap stay untouched. This standalone change owns its concrete delivery scope, references matching evidence and never marks unrelated existing tasks complete. Archived specifications remain authoritative.

## Migration Plan

1. Audit pinned branch heads, existing code/specs, upstream contracts and compatible runtimes; write revision-bound gap/evidence matrix.
2. Implement data backends and temporal support plus independent state PPO baselines in parallel.
3. Produce synthetic SO-101 LeRobot/Lance datasets, lightweight augmentation, teleop and Mimic; implement independent native policy adapters and evaluation.
4. Qualify ACT, SmolVLA, LeWAM offline-to-Arena; visual PPO and distillation.
5. Qualify G1 locomotion/tracking, simulated teleop/datasets, distillation, then resource-gated SONIC/GR00T/hierarchical execution; WAM feasibility.
6. Cross-backend/local/Ray regression, tutorials and final evidence matrix. Retain existing formats/configs/checkpoints and use opt-in capabilities; rollback by selecting original backend or scenario. No automatic hardware or model promotion.

## Open Questions

Exact compatible upstream versions, available simulated input devices (especially G1 XR alternatives), actual LeWAM feature contract and VRAM, GR00T/SONIC integration and consumer lock compatibility are implementation gates, not assumed solved. Confirm Arena native metrics and task versions, and define explicit quality thresholds/budgets before benchmark execution. No physical G1 availability is assumed or required.
