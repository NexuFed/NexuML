# Parallel implementation and experiments

Start §§1–5 together. Run `openspec validate improve-so101-grasp-and-recovery --strict` at intake and on completion. Section numbers group owners, not execution order. Use the smallest dependency below. A site may begin with fixtures while another restores A3. Sections 6–8 are rolling queues. No global barrier before experiments. Check off work with evidence and report partial or blocked work by task ID.

| Ready work | Requires | Preferred site |
| --- | --- | --- |
| Common fixtures, teacher, masks, flow learner and event tests | Source checkout only | All three, separate worktrees |
| Frozen controls and diagnostics | 1.1 + local 1.2 | Local PC and NexuCluster, split by stride |
| T1 and T3 | 3.1 + site 1.2, IK data for T1, scratch path of 3.2 for T3 | ika-cluster |
| T2 | T1 checkpoint + 3.2 | ika-cluster, alongside T3 |
| S1 ordinary IK control | A3 + D1 + ordinary supplement + 1.3 | Local PC or free offline worker |
| S3 IK recovery | 2.2 + 4.1–4.3 with IK | Local PC or spare cluster GPU |
| R1 and R2 | 5.1–5.4 online path + A3, D1 and replay verification for R2 | NexuCluster, separate allocations |
| S2 PPO data | 3.4 + ordinary PPO supplement | First available offline slot |
| S4 PPO recovery | 3.4 + 4.1–4.4 | First available offline slot |
| R3 combined | One eligible corrective parent + selected R1/R2 recipe | First compatible visual RL slot |
| Scoring | Any verified export and matched comparator | Free render workers, shard by family |

All fits require the local resource check, pinned inputs and recorded comparison settings from §1 for that fit only. Queue R1 and R2 independently. A failed teacher must not hold up S1, S3, R1 or R2. If no corrective parent is eligible, record R3 as blocked. See [design](design.md) for all budgets and decision criteria.

## 1. Coordination and data

- [ ] 1.1 Pin both source revisions, D1, A3 trainer and package, processor, model and normalizers. Verify artifact hashes and immutable parentage. Publish the shared transition fixture and classify training, diagnostic, teacher-admission, development and reserved families.
- [ ] 1.2 Preflight each site independently. Record availability, compatible task types, existing load, measured scratch, GPU limits, Isaac rendering and storage access. Assign private output prefixes, concurrency limits and spillover slots.
- [ ] 1.3 Lock each comparison's inputs, limits, seeds, exposure targets, predeclared screens and stopping decisions. Test exclusive job claims, interrupted publication, verified transfer and resumption. Release each runnable job immediately.

## 2. Local PC — common measurement and A3 controls

- [ ] 2.1 Verify equal-noise training, restored and exported A3 preprocessing and action chunks. Check camera mapping, jaw units, prompt tokens, image layout and normalization. Test fixed reset and replay parity across scoring sites.
- [ ] 2.2 Implement and calibrate shared manipulation events with positive and negative replays. Include late misses, loss while closed, drops after a latched pickup, successful retry and false-trigger controls. Preserve the native predicate.
- [ ] 2.3 Reproduce A3 at stride 33 and independently score stride 8. Publish a training-only failure bank as misses arrive. Verify branch restoration or replay before releasing each family to the two teachers.
- [ ] 2.4 Run spatial probes and held-out diagnostic feature readouts. Verify expert round trips before testing relative joint and constrained Cartesian alternatives separately. Record whether perception or command errors justify further work.

## 3. ika-cluster — privileged teacher

- [ ] 3.1 Share one goal-conditioned observation builder across BC, state-only simulation and camera-enabled collection. Test pre-command timing, origins, goal and side changes, privileged isolation, continuous jaw and absence of rendering in state training.
- [ ] 3.2 Implement configurable BC initialization and scratch PPO, curriculum, reward diagnostics and measured environment scaling. Preserve legacy teacher loading and distinguish scratch provenance. Test reward exploitation and unchanged native placement.
- [ ] 3.3 Launch T1 and T3 independently, then T2 on the first valid T1 parent. Compare on matched non-reserved starts and student misses. Select and freeze candidate teachers before qualification.
- [ ] 3.4 Apply existing teacher floors and IK usefulness checks per goal and side. Verify receipts, export reload and rejection of mismatched or unqualified actors. Record qualified ordinary PPO demonstrations with cameras. Publish verified shards without waiting for correction collection.

## 4. Local PC and spare workers — corrective learning

- [ ] 4.1 Support student plus explicitly selected IK or qualified PPO intervention. Add bounded takeover modes, reset policy queues on return and recalculate grasp geometry on retry. Exercise all branches with a fixture teacher first.
- [ ] 4.2 Connect existing paired correction windows to native SmolVLA. Test masked offsets, isolated shadow labels, valid zero actions, interrupted windows, wrong roles, held-out ancestry, prompt mapping, dynamics retention and exact valid-element gradients.
- [ ] 4.3 Start IK collection on the first verified training miss from 2.3 without waiting for the full control panel. Capture ordinary and corrective versions independently. Validate success, outcome provenance and actual exposure. Verify append leaves D1 and resumed readers unchanged.
- [ ] 4.4 Once a teacher qualifies, replay the same training misses with PPO. Attribute unmatched starts, incomplete recoveries and rejected labels. Publish separate ordinary and corrective PPO memberships under the existing data contract.

## 5. NexuCluster — frozen-VLM online training

- [ ] 5.1 Add the opt-in flow learner with a synthetic CPU test. Verify conditional densities against a reference, unit ratio before updates, clipping, finite gradients, current policy version and no regression to conventional PPO.
- [ ] 5.2 Implement decision-level rollout storage, per-worker queues, discount and advantage handling. Test unequal lengths, prompt switches, early success, timeout, padding, rollout cuts, asynchronous episode resets and stale sample rejection.
- [ ] 5.3 Connect native A3 action flow and a separate privileged critic. Match the baseline sampler with exploration disabled. Verify frozen tensors, trainable updates, no simulator-state leakage and camera-conditioned live interaction. Implement optional supervised replay independently.
- [ ] 5.4 Verify a real optimizer update, actor synchronization, checkpoint continuation and standalone export on the visual worker. Check precision, ratios, value loss, clip fraction, memory, throughput and per-goal behavior. Release R1 as soon as the no-replay path passes and R2 after its replay test.

## 6. Rolling training queue

- [ ] 6.1 Launch the D1-only continuation and S1 ordinary IK control. Start S3 on the first matched IK recovery cohort. Compare per-source and per-goal valid exposure at fixed update budgets.
- [ ] 6.2 Launch S2 and S4 as their own qualified cohorts become ready. Compare S1/S2, S3/S4 and ordinary versus recovery within teacher. Report common parent support and exclusions.
- [ ] 6.3 Run R1 online-only and R2 online plus D1 replay from independent A3 copies. Match interaction budgets, report replay cost and compare with the stride-8 zero-update parent. Monitor both goals and stop compromised runs independently.
- [ ] 6.4 Run R3 from the selected corrective parent with the chosen online recipe. Include its unchanged parent and matched continued imitation. Do not wait for unrelated secondary experiments.

## 7. Continuous scoring and decision

- [ ] 7.1 Score immutable exports as they arrive. Verify shard completeness, unique attempts, matched controls and unchanged native limits. Keep assisted, nominal, shifted and verified post-miss outcomes separate.
- [ ] 7.2 Report alignment, contact, lift, empty transport, autonomous second closure, relift, per-tray placement, instruction controls, paired uncertainty, latency and resource use. Rescore finalists and parents at a common stride.
- [ ] 7.3 Repeat promising recipes from an independently trained seed-42 parent. Check both per-tray floors and the paired language criterion per seed. Report negative or inconclusive findings. Keep reserved evaluation closed.

## 8. Integration and handoff

- [ ] 8.1 Run installed public regression tests without private dependencies, private SO-101 integration tests, original scenario and export compatibility, and targeted native smoke checks. Verify resume advances the same training run.
- [ ] 8.2 Demonstrate collect, append, train, resume, export, Viser and separate evaluation through existing commands. Record exact reproducible commands, pinned versions, useful checkpoints and results privately. Keep only reusable code and concise operator guidance in Git.
- [ ] 8.3 Reconcile every job and blocker, verify durable artifacts and release campaign-owned compute. Run `openspec validate improve-so101-grasp-and-recovery --strict`. Keep engineering completion distinct from learning outcomes and leave unrelated changes untouched.
