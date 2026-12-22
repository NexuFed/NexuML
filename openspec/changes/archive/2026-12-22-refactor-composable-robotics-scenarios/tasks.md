# Tasks

Keep original task IDs for existing receipts. [Expansion](../../expand-robotics-models-and-embodiments/tasks.md) takes 3.5, sections 9–10 and the additional robot and model parts of 5.2 and 12. Historical checked items retain their original evidence scope.

## 1. Preserve existing behavior

- [x] 1.1 Inspect current branch heads, local instructions, uncommitted workstation edits, active specs and saved factory names. Map companion changes to their owning repositories. Record which existing commands and packages must survive.
- [x] 1.2 Capture regression fixtures for joint PPO/SAC/TD3, lift ACT/Diffusion, pooled SmolVLA and G1. Include resolved task identity, tensors, timing, normalization, decoded actions and representative old exports. Record unavailable artifacts explicitly.

## 2. Make the first local comparison work

- [x] 2.1 Write failing tests for push-only, each stack order, a pair, all four and an added compatible task. Cover missing labels, invalid budgets, split leakage, reordered indices and unseen evaluation prompts.
- [x] 2.2 Move subset, weights, sampling budget and seed into the NexuLibrary scenario. Reproduce the old four-task preset. Report train-only statistics, parents, windows and observed exposure. Keep held-out attempts intact.
- [x] 2.3 Decouple the export catalog from recorded labels. Remove concrete cohort branching from SmolVLA. Verify processor inputs, prompt changes, selective resets and seeded standalone export parity without recordings.
- [x] 2.4 Replace private specialist comparison scripts with maintained scenarios. Score push-only and pooled packages across their common catalog and retain per-task outcomes. Test matched resets, paraphrases and impossible or unknown instructions.

## 3. Share model and learner code

- [x] 3.1 Extract the public LeRobotPolicy definition and common runtime from ACT. Migrate ACT and Diffusion and verify native loss, masks, gradients, normalization, action chunks and reload parity.
- [x] 3.2 Adapt private SmolVLA to the shared contract. Preserve native processing, trainable parameter selection and inference. Check public wheel imports without private packages or Isaac.
- [x] 3.3 Extract compatible HuggingFaceTransformer loading from existing pretrained code. Verify named inputs, offline cache, explicit fetch, freeze settings and a real consumer. Regression-test existing audio, timm and vision paths.
- [x] 3.4 Move shared chunk assembly out of ACT. Derive temporal views from compatible recording and model contracts. Replace PPO-first algorithm swapping with explicit learner selection. Test fresh rollouts versus replay.

## 4. Simplify the workstation path

- [x] 4.1 Compose existing collection and conversion behind nexuml collect. Test explicit splits, failed attempts, duplicate parents, partial failures, reusable output and online training without data preparation.
- [x] 4.2 Resolve required SO-101 assets, processors and codec setup through standard entry points. Remove user-facing model wrappers and hidden environment dependencies. Test missing inputs, opt-in fetching and offline fitting without simulator startup.
- [x] 4.3 Implement run-directory resume using existing checkpoint restoration. Test interrupted and incomplete runs, ambiguous choices, preserved exports, standalone export and printed artifact paths.
- [x] 4.4 Resolve play/evaluate defaults via trusted handoffs. Preserve explicit overrides and legacy paths. Test paced playback, individual and all-task evaluation, immutable package identity, failed episodes and independent MLflow records.

## 5. Migrate and verify the scenario catalog

- [x] 5.1 Migrate SO-101 task-first recipes incrementally. Separate independent tasks from sequences. Compare old and new resets, success predicates and observation contracts, including push dwell, tray versus region, both stack orders and privileged actors.
- [x] 5.2 Regression-test existing robot and model entry points, saved bindings, MuJoCo humanoid and tutorial consumers. Leave new robot runs and qualification to expansion. Preserve native controller and evaluation differences. Retire duplicate code only after compatibility checks.
- [x] 5.3 Update WORKSTATION.md and EXPERIMENTS.md using actual shipped commands. Keep one setup, optional collection, train, watch, score, resume and MLflow discovery. Remove stale examples and check links.
- [x] 5.4 Run targeted and installed-package tests, lint, type checks, relevant CI and strict OpenSpec validation. From clean checkouts run the maintained online, recorded and multi-task examples. Record exact revisions, commands, package identities, scores and unavailable checks.
- [x] 5.5 Update the existing evidence record with the five conditions for PPO, ACT, SmolVLA, FLUX 3 Action, LeWAM and Cosmo. Distinguish recipes, reproduction, learning and D9, with separate forecast results. Do not mark missing evidence as passed.
- [ ] 5.6 Obtain laptop Viser/MLflow and unaided second-operator evidence using the guide. Review the final diff for unnecessary abstractions, branch-specific workarounds and accidental public dependencies. Leave unmet checks open and preserve the existing merge hold.

## 6. Private pipeline composition and local transfer

- [x] 6.1 Reuse existing layer keys, policy adapters, checkpoint selectors and loss handling. Map code ownership to the design. Keep all new concrete heads, VLA/WAM adapters, robot logic and training recipes private. Check public wheel contents and isolated imports.
- [x] 6.2 Build a private regression reference using a pretrained encoder, state projection and conditional MLP through ordinary pipeline layers. Train with masks and export an actor without future targets. Verify frozen and trainable state.
- [x] 6.3 Demonstrate selective native SmolVLA expert adaptation and a compatible pretrained VLA or WAM feature boundary feeding a new head. Preserve upstream processor parity and reject unsupported extraction.
- [x] 6.4 Resolve stable semantic component groups from pipeline stages or native mappings. Report parameter and buffer membership, tied weights, trainability and counts. Test strict partial transfer, conflicts, unknown keys, incompatible semantics and unchanged excluded state.

## 7. Physical execution and normalization

- [x] 7.1 Implement explicit physical, checkpoint and selected-train-only normalization choices. Persist transforms in exports and check compatibility on transfer. Test constant and near-zero state and gripper variance through actual decoded open/close commands on a push-only fit.
- [x] 7.2 Separate checkpoint-specific dimensions from robot-specific projections. Use SO-101 and deterministic fixtures for additional interfaces. Verify physical tensor semantics, camera and arm order, delta/absolute commands, Cartesian rotations, frame, gripper and control periods with positive and negative tests.
- [x] 7.3 Exercise horizon one and chunked inference through the existing runtime. Verify stride, prompt changes, partial reset, no double buffering, actual timing and a two-rate reference/controller test with stale inputs.

## 8. Complete private action heads

- [x] 8.1 Implement conditional diffusion training and iterative reverse sampling with configurable noise schedule, target, inference steps, masks, generator and checkpointed settings. Verify noise construction and reverse steps numerically.
- [x] 8.2 Implement conditional flow-matching training and inference with sampled times, interpolation, velocity targets and configurable integration. Test direction, endpoints and a known velocity field.
- [x] 8.3 Compare all three heads under a common backbone, action encoding, split and budget. Test mask invariance, finite gradients, small-set overfit, resume, seeded export and reload, actual simulated playback and scores. Record latency, memory, success and failures separately.

## 11. Sequential learning and optional automation

- [x] 11.1 Demonstrate a compatible video-only objective, labeled action fitting and refinement through independent scenarios. Include a maintained fit with actual correction recordings and mixed video and action supervision. Verify missing-label handling, executed versus corrected actions, train-only targets and weighted loss gradients.
- [x] 11.2 Implement explicit parent-checkpoint selection and lineage using existing training mechanisms. Verify fresh child optimization versus exact interrupted continuation, including native state and previous artifact preservation. Reproduce the flow-matching four versus two-plus-two failure. Verify sampling cursor, RNG and tensor equality through an epoch boundary under deterministic settings.
- [x] 11.3 Add optional ordered chaining through the existing train entry point. Run one ordinary scenario per phase and hand off its completed checkpoint. Verify manual parity, failure in the middle, incomplete artifacts, changed parents and restart without repeating completed phases.

## 12. Expanded acceptance

- [x] 12.1 Extend the workstation guide with short tested commands for SO-101 native and composed policies, manual phases and optional chaining. No extra user scripts. Verify from clean installs and retain the operator checks in 5.6.
- [x] 12.2 Extend existing evidence with SO-101 heads, SmolVLA, physical interface fixtures and phase lineage. Record unavailable pairs explicitly. Re-run affected tests, CI and strict validation. Keep earlier task receipts and D9 criteria intact. Review public/private boundaries and maintain the merge hold pending human review.
