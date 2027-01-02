## 1. Reproduce the baseline and qualify execution

- [ ] 1.1 Verify the live source tips, prior campaign artifacts, worker mount/quota, synced capacity, and concurrent checkpoint/export budget; reconcile storage and all owned allocations.
- [x] 1.2 Recover original A3 data, model, configuration and observed training metadata; compare with the 500-update policies, explicitly naming any missing fields.
- [x] 1.3 Reproduce A3 from the verified original pretrained initialization or closest supported recipe, reload and score on identical physical starts. The 10,000-update reconstruction placed 7/16 versus 6/16 for the original A3 package on the same sixteen starts with the current scorer. Both packages independently reloaded; exact historical draw order remains unavailable.

## 2. Establish learnability

- [ ] 2.1 Record actual LR, per-component gradients and updates, frozen integrity, loss, coverage, valid exposure and joint/jaw errors by phase.
- [x] 2.2 Fit one successful demonstration (B1); compare its recorded inputs, teacher-forced live replay, and independent fully closed-loop rollout.
- [ ] 2.3 Qualify fixed-layout training and repeated scores (B2) and train/unseen development layouts (B3).
- [ ] 2.4 Compare short and historical schedule and advance viable SmolVLA/ACT/W1/W4 checkpoints at the documented budgets using true continuation.

## 3. Compose and score the manipulation curriculum

- [x] 3.1 Wire C0–C3 native pre-grasp, grasp and sustained-lift predicates, fixed/random resets, ordinary CLI scenarios, and expert verification. Native expert archives verified C0 5/5, C1 5/5, C2 4/4 and C3 2/2; fixed-layout repeats share their physical family.
- [x] 3.2 Wire C4–C7 fixed/randomized, language-conditioned and disturbance placement through existing native task, reset and collection components; verify expert execution. Verified C4/C5 placement, both C6 prompts at identical starts, and C7 recovery after measured collection and evaluation disturbances.
- [x] 3.3 Compare matched curriculum-versus-direct training on full placement, including replay, independent reload and eligible larger development panels. Matched C5 pilot: 9/16 training placements per arm and 1/16 curriculum versus 0/16 direct on unseen layouts; both independently reloaded and replayed. Neither arm qualified for a larger comparison.

## 4. Diagnose grasp and recovery

- [x] 4.1 Add synchronized measured telemetry and verify frame timing, pad/link and contact identities, units, capture and unsupported values. The native Newton pad-contact qualification and matched A3/IK traces verified exact red-cube counterparts and 20 Hz pre-action synchronization. Pad midpoint and aperture are collider-center proxies; focused tests verify units, base-frame conversion and unavailable contact readings.
- [x] 4.2 Compare IK and successful/failed A3 by phase in physical units; recheck exact simulator/sensor/RGB reset and report approximate diagnostics separately. Measured event-aligned geometry and contact distinguish an empty closure from post-lift contact loss. Sixteen fresh stride-control pairs matched geometry, velocities, policy state and both RGB samples. Mid-episode restoration still failed its original exact guards; approximate recovery runs are reported separately.
- [ ] 4.3 Compare E1–E4 on verified genuine student prefixes, preserving official scoring time and distinguishing physical causes from out-of-time.
- [ ] 4.4 If genuine recovery yields enough verified labels, repeat the matched corrective versus ordinary IK contrast; otherwise report the verified deficit.

## 5. Diagnose WAM dynamics and qualify skills

- [ ] 5.1 Report W6 forecasts versus persistence, causal velocity and action controls by horizon/motion/phase; verify balanced weighting, displacement targets, and per-objective shared gradients.
- [ ] 5.2 Compare W1, W4 and qualified W6 physical supervision under matched learned manipulation conditions.
- [ ] 5.3 Qualify independent visual pick-and-place, stable red-on-blue stacking and visible-target pushing references with distinct native datasets and the common policy contract.
- [ ] 5.4 Evaluate all local policies and the centralized language-conditioned baseline on each skill, including matched instruction controls and independent replication where supported.

## 6. Handoff

- [ ] 6.1 Validate all three open changes, verify the integrated implementations, and deliver the combined report with artifacts, curves, synchronized playback, resources, reproduction commands and recommendation for future skill transfer.
