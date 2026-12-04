# Implementation tasks

All tasks are initially open. This is one standalone proposal with six workstreams. Reuse matching branch evidence; do not modify other proposals, mark unrelated requirements complete, or add parallel compiler/session/trainer/CLI. Implementation must preserve existing user work and coordinate compatible revisions across the three branches.

## 0. Baseline audit and execution plan

- [x] 0.1 Re-read named branch heads and canonical/active OpenSpec requirements; produce revision-bound gap and ownership matrix (existing vs missing vs unverified). Identify exact existing APIs and regression baseline.
- [ ] 0.2 Pin compatible Isaac Lab/Sim/Arena/Mimic/Teleop, TorchRL, LeRobot, Lance, LeWAM, GR00T and SONIC versions, assets/licenses/trust, consumer lock, input devices and GPU requirements. Document approved resource gates; no large downloads or rental without authorization.
- [x] 0.3 Run baseline classical/supervised, current state PPO, LeRobot source and SO-101 recipe tests. Freeze native task contracts and proposed held-out evaluation protocol. No changes to NexuFL.

## 1. Dataset foundation — NexuML

- [x] 1.1 Extend existing DataSpec/NexuDataset/SuperDataset and backend registry with optional episode/stream/time/feature capabilities; maintain independent sample and industrial stream compatibility.
- [x] 1.2 Extend existing LeRobotDataSource local reader with native temporal offsets/history/actions/future observations, padding/valid masks and episode-aware mapping; retain single-frame and split behavior.
- [x] 1.3 Add standard LeRobot v3 ExportBackend/native writer and ExportedDataset/read adapter: numeric features, text/tasks, metadata, video, optional lossless auxiliary sensors, finalize/cleanup and native upstream round trip.
- [x] 1.4 Add general-purpose native Lance read/write backend for ordinary tensor/tabular datasets; separately qualify LeRobot-compatible Lance profile using upstream conversion and reader, including encoded-video parity and explicit unsupported write/edit behavior.
- [x] 1.5 Integrate both backends into existing dataset export/inspection/loading CLI and SDK; handle ordered raw episodes rather than training-transformed samples; support local paths, no automatic uploads.
- [x] 1.6 Implement episode/source/parent-group splits, temporal alignment, metadata/provenance, train-only normalization, data-quality validation, missing/stale/invalid samples and explicit quarantine/rejection.
- [x] 1.7 Benchmark ordinary and episodic datasets across formats for size, write/read/decode/window throughput, workers/RAM and GPU feed. Qualify optional S3/object-store support independently; retain existing backend regressions.

## 2. Recording, conversion and augmentation — NexuML + NexuLibrary

- [ ] 2.1 Reuse native Isaac recording and existing environment/evaluator lifecycle for direct simulated episode collection from teleop, scripted/IK, PPO teacher and autonomous rollouts; configurable sensors, outcomes, rates, action semantics, optional privilege metadata and bounded writes.
- [ ] 2.2 Implement schema-aware HDF5/Mimic import, compatible sensor replay/re-render when RGB missing, explicit version/unit/action mapping, frame/action/timing parity and failure cases.
- [ ] 2.3 Integrate existing Isaac Capture native output where supported, otherwise documented conversion; implement LeRobot and ROS 2 MCAP source adapters with configurable field/topic mappings and fixture/approved recording tests for multi-rate real data. Hardware not required.
- [ ] 2.4 Integrate native Isaac simulation teleop for SO-101 and G1 with supported virtual input/retargeting/controller, start/stop/reset, data capture and no real actuation. Verify actual human teleop where a compatible input device exists; scripted data cannot substitute. G1-specific proof in §5.
- [ ] 2.5 Integrate native domain randomization and cheap temporally consistent torchvision/Kornia-style augmentation, configurable training transforms versus persistent variants; preserve geometry, calibration and source grouping.
- [ ] 2.6 Run native Isaac Lab-Mimic annotation/generation and HDF5-to-LeRobot/Lance conversion, source/seed/parent lineage and native task success. Validate separate train/held-out derivatives.
- [ ] 2.7 Audit optional Cosmos Transfer version, conditioning and approved VRAM; implement thin resource-gated augmentation with temporal/multiview/action alignment and reject invalid generated samples. Keep cheap path independent; explicitly mark blocked optional work.
- [ ] 2.8 Implement curation by outcomes and intervention intervals, proposed/commanded/executed actions and eligibility for imitation versus world prediction/reward learning; protect independent benchmark data.

## 3. Learning and execution — NexuML + library adapters

- [ ] 3.1 Audit and reuse existing typed PipelineLayer/nn_module and NexuLibrary PreTrainedModel Hugging Face loading for compatible backbones; implement thin native policy adapters for actual ACT, SmolVLA, LeWAM and GR00T, exact revisions/processors/trust. No generic inference-only HF pipeline for training; no automatic remote code or downloads.
- [ ] 3.2 Extend existing data/loss/optimizer seams for masked native ACT/SmolVLA/LeWAM training within NexuSession/Lightning; model-specific loss/output, explicit freeze/PEFT scope, reproducible precision/optimizer/checkpoint and simulator-free CPU/GPU smoke.
- [ ] 3.3 Complete visual PPO and asymmetric critic using existing TorchRL, plus online teacher/student distillation; privilege barriers, GPU-native rollout, frozen teacher, real parameter changes.
- [ ] 3.4 Complete CompiledPolicy processor/normalizer/action adapter integration, per-env observation/latent history, action chunk horizon/replan stride, partial reset and masks; clean-process reference sequence parity and packaged inference without simulator/learner.
- [ ] 3.5 Integrate compatible GR00T pretrained and SONIC controller/training components under existing lifecycle; verify native objective, exact embodiment, checkpoint contracts and trainable groups. Report genuine incompatibility/resource blockers; no second trainer. Optional VLA RL only with valid head-specific objective.
- [ ] 3.6 Extend policy composition and asynchronous multi-rate execution for high-level G1 VLA/WAM and qualified low-level controller, explicit action types/rates/freshness/cancel/reset/limits/device placement; measure deadlines/latency; ordinary pipelines remain unchanged.
- [ ] 3.7 Reuse existing independent evaluation and recording hooks to evaluate exported packages, native task metrics and optional collection episodes. Keep private checkpoints, inference artifacts and numerical model state distinct.

## 4. SO-101 reference scenarios — NexuLibrary cleanup/nex-212-library-configs

- [ ] 4.1 Reuse existing SO-101 task/embodiment/config directories and Arena integration; retain joint reach, imitation and imitation-initialized PPO. Pin physical-contact/release task and six-action convention, common held-out initial states.
- [ ] 4.2 Implement and actually train state PPO from scratch with MLP actor/critic, native reward, privileged state and fresh held-out evaluation; compare to matched native baseline. Export teacher checkpoint.
- [ ] 4.3 Create an entirely simulated SO-101 dataset with front/wrist RGB, state, action, instruction, timing, outcome and provenance via scripted/IK and trained PPO teacher; add sim teleop and Mimic collection when supported, cheap augmentation and separate failures. Export to standard LeRobot and compatible Lance, verify frame/window parity using both readers; no physical hardware or real video.
- [ ] 4.4 Train ACT from scratch on generated dataset (not pretrained-only), actual updates, masked loss, resume, complete export/reload and closed-loop Arena evaluation.
- [ ] 4.5 Fine-tune actual pretrained SmolVLA on compatible generated data, preserve native processors and trainable groups; add multi-object/instruction-conditioned task, pre/adapted comparison, resume/reload and closed-loop Arena metrics.
- [ ] 4.6 Integrate and train maintained lightweight LeWAM (from scratch or compatible checkpoint), actual action and future-observation losses, held-out horizon-wise prediction/action metrics, resume/reload and matching Arena closed-loop execution; validate action-conditioned prediction if supported.
- [ ] 4.7 Independently train camera/proprioception PPO from scratch, then teacher/student distillation with frozen teacher on visited states; no privileged actor inputs. Compare success, sample budget, memory, latency and control rate to teacher; export/reload.
- [ ] 4.8 Run common held-out SO-101 Arena benchmarks using exported policies, comparable contracts, seeds/goals and outcomes; compare unaugmented vs cheap augmented/Mimic where applicable. Record actual results, not just smoke success.

## 5. G1 reference scenarios — NexuLibrary cleanup/nex-212-library-configs

- [ ] 5.1 Pin maintained 29-body-DoF G1 asset, hand variant, actuator ordering, low-level controller and action contracts; use native Isaac tasks, separate locomotion from loco-manipulation. No physical G1.
- [ ] 5.2 Train state PPO locomotion and separate motion tracking from scratch, native fall/tracking outcomes, checkpoints and independent held-out native Isaac evaluation; compare matched RSL-RL reference.
- [ ] 5.3 Train privileged teacher/deployable student distillation, real gradients, resume/export and independent metrics.
- [ ] 5.4 Perform human teleoperation in Isaac using maintained simulated input/controller where available; record G1 camera/state/controller targets/executed actions/instructions/outcomes, replay, Mimic and export validated LeRobot and Lance datasets. Explicitly distinguish teleop IK actions from trainable WBC/motion-token targets. No hardware prerequisite; missing input device blocks only actual human-demo proof.
- [ ] 5.5 Integrate and qualify compatible SONIC or maintained equivalent whole-body controller, pretrained inference and actual continued RL/distillation learning within existing seams; resource-gated checkpoint/latency/stability evidence.
- [ ] 5.6 Integrate compatible pretrained GR00T with qualified G1 WBC, fine-tune on simulated demonstrations, validate native processor/controller mappings and actual updates/resume/export. Evaluate G1 loco-manipulation in Isaac Lab-Arena with held-out goals, hierarchical control and measured latency. Resource-gated; N1.7 preferred where verified, document version-matched native fallback separately.
- [ ] 5.7 Produce lightweight G1 WAM feasibility report (LeWAM adaptation or maintained alternative, reduced action space, GPU memory, licenses/data/controller compatibility). Execute bounded real training and Arena evaluation only if feasible/approved; optional experiment, no large model mandatory.

## 6. Evaluation, execution, tutorials and release qualification

- [ ] 6.1 Extend existing independent evaluator/Arena integration for SO-101 and G1 manipulation; native Isaac fall/velocity/motion metrics for locomotion/tracking; verify actual task outcome, fresh environments, seeded reset, export parity and optional media/recording. Do not invent Arena task support.
- [ ] 6.2 Freeze benchmark datasets/goals/seeds and distinguish smoke vs learned quality, compare matched upstream baselines and report sample counts, uncertainty, failure modes, resource utilization and latency. Keep benchmark episodes out of subsequent training; record a separate feedback/curation run.
- [ ] 6.3 Qualify local and Ray Jobs execution with existing profiles, GPU placement, headless/read-only visualized evaluation, bounded recording and offline training without Isaac imports. Preserve current viewers and no unnecessary CPU copies.
- [ ] 6.4 Run classical and supervised ML regressions, optional-dependency/discovery tests, old dataset/export/backends, scenario serialization and existing SO-101 examples; test malformed data, incompatible action/embodiment, resume and clean policy artifacts.
- [ ] 6.5 Extend NexuML docs/CLI/SDK guidance and NexuMLTutorial rg/robotics: small public simulated dataset generation, standard LeRobot and Lance conversion, temporal views, simple offline policy, Arena/native evaluation and local/Ray examples. No proprietary NexuLibrary required for public tutorial.
- [ ] 6.6 Publish revision-bound acceptance matrix with commands, exact source/model/dataset identities, actual updates, checkpoint/reload, held-out outcomes, backend benchmarks and explicit resource/device blockers. Validate this change with `openspec validate add-episodic-physical-ai-learning-workflows --strict`. Keep unrelated proposal statuses and archived specs intact.

## Milestone gates

M1 (dataset foundation + state PPO): §1, §4.1–4.2 and §5.1–5.2 can proceed in parallel. M2 (synthetic SO-101): §2 + §4.3; at least one valid fully synthetic native dataset opens from both formats. M3 (offline learning): §3.1–3.4 and §4.4–4.8; actual trained ACT, SmolVLA and LeWAM evaluate in Arena. M4 (G1): §5, including simulated data and hierarchical VLA; resource-gated required items stay open if blocked, WAM feasibility is mandatory but training conditional. M5 (qualification): §6. No physical G1, physical SO-101 or MuJoCo requirement for these milestones; no automatic deployment or NexuFL work.
