## 1. Common setup on ika-cluster

- [x] 1.1 Read design and all deltas. Validate this change strictly. Inventory branches, dirty files, installed builds, retained patches and actual BC/PPO checkpoints. Preserve unrelated work. See the campaign `HANDOFF.md` for the v12, D1, and A3 verification receipts.
- [x] 1.2 Verify authorized context, namespace, quota, available GPU slots, rendering, mount backing, source digests and per-job storage. Record existing jobs. Set finite limits and unique attempt IDs before dispatch. See `HANDOFF.md` for the successful dual-camera 117-tick capture and the bounded ika attempt manifests.
- [ ] 1.3 Freeze the common action, sensor, layout, private split and scoring contract. Register family IDs, tolerances, paired comparisons, budget and stop rules. Assign one owner per shared file. Launch 2–5 concurrently. Use legacy fixtures until randomized scenes pass.

## 2. A — Diagnose current policies

- [x] 2.1 Replay matched IK through train and export transforms to applied commands. Verify raw/live pixels, state, time, control and gripper parity. Detect seeded negative controls. The `ik-audit-tmpfs-02` receipts show all 117 ticks placed, maximum normalized-command difference 5.96e-8, maximum applied-target difference 1.19e-7 rad, exact jaw targets and both negative controls detected.
- [ ] 2.2 Measure five-position sensitivity per axis and phase for BC and each verified PPO actor. Include fixed-noise camera interventions, instruction swaps and physical tray swaps.
- [ ] 2.3 Measure signed pre-contact shifts and strides 1/4/8/33. Report first divergence, closure error and adaptation after the first fresh decision. Save matched videos with synchronized policy inputs.
- [ ] 2.4 Reproduce any defect on a minimal case, fix it at the responsible layer, add a regression and repeat affected comparisons on the fixed build.

## 3. B — Reference learners

- [x] 3.1 Stage one immutable D1 and isolated upstream environment. Verify input, output, loss, optimizer and first-update parity. Record actual differences. The matched four-row CUDA diagnostic agreed on processed tensors, loss output, all 155 clipped gradients and all 155 updated tensors; optimizer slots and 347 frozen tensors also matched. The ordinary trainer accumulation and stock upstream CLI differences are documented separately.
- [ ] 3.2 Run matched SmolVLA schedules from design §B, preserving checkpoints and actual exposure. Verify resume, export and common native playback.
- [ ] 3.3 Run matched ACT controls. Record unsupported pairings explicitly. Put curves for both trainers and the controls on the same development starts.

## 4. C — Randomized data and correction

- [ ] 4.1 Add opt-in joint layouts and tests for legacy compatibility, seeded replay, side balance, reachability, visibility, separation, bounded rejection and lane isolation.
- [ ] 4.2 Verify colliders, cameras, scorer, history, IK and recorded labels follow both moved trays. Test original and shifted centers, wrong tray, held cube and independent reset.
- [x] 4.3 Qualify clean and perturbed IK in the actual controller. Generate D2 and D3 with provenance and replay audits. Keep originals immutable. Verified the D2 append, both signed D3 snapshots and their intervention masks, plus six native successful replays spanning both prompts and clean/+20 mm/−20 mm conditions.
- [ ] 4.4 On a verified student, collect D4 from training visits. Validate takeover continuity, terminal masks and action labels. Train and reevaluate two successive rounds with equal-budget additional-IK controls.
- [ ] 4.5 Report attempted, recovered, excluded and consumed examples per family. Compare clean retention and conditional recovery separately.

## 5. D — Spatial controls

- [ ] 5.1 Cache frozen visual features on disjoint families. Run both probe types and all camera, mean, joint-only and shuffled baselines. Compare live and recorded localization error with grasp clearance.
- [x] 5.2 Verify true-pose IK and small state-conditioned imitation on the common controller. Compare matched outcomes. Assert privileged inputs cannot enter deployable visual actors or exports. On two matched families, both goals gave 4/4 placements for IK and 0/4 for the diagnostic imitation fit. The visual export contains only RGB, policy joint state, and instruction.

## 6. Synthesis

- [ ] 6.1 Reconcile run manifests and paired uncertainty by goal, seed and distribution. Replicate promising contrasts at seed 42. Report measured, unsupported and inconclusive findings separately.
- [ ] 6.2 Verify collection, inspection, training, export, Viser playback and evaluation from the updated robotics README. Run affected tests and strict validation. Keep one maintainable scenario path.
- [ ] 6.3 Deliver metrics, representative success and failure videos, commands, resource accounting and a recommendation for EXIST under the campaign root. Update HANDOFF.md, reconcile jobs and release owned resources. Leave incomplete tasks open. Do not start federation or merge.

The January 1 [combined comparison](/mnt/seaweedfs/experiments/simplify-nexufl-ml/nexuwam/COMPARISON.md) records restored IKA storage and both step-500 outcomes: 0/8 placements per goal on matched starts, versus A3's 3/8 per goal. Both resumed fits reached update 501 with 15,624 valid action scalars and identical goal counts.

On 40 matched families per goal, A3 placed 27/80, round-one DAgger 23/80, and its matched ordinary-IK continuation 22/80. DAgger minus ordinary was +1.25 percentage points (95% paired-family bootstrap −2.5 to +5.0); DAgger minus A3 was −5.0 points (−13.75 to +3.75). Round two logged eight genuine student-state takeovers, 706 expert ticks, zero completed recoveries, and zero newly eligible imitation anchors. Ordinary IK placed 8/8 from the same initial conditions. The second training comparison remains open. Keep EXIST closed.
