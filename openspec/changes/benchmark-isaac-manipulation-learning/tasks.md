# Tasks

Use design sections 1–6 for experiment conditions and budgets. Start sections 2–4 concurrently after the shared setup. Run independent tasks as inputs become available. Link evidence to each completed item. Keep blocked work open and report measured misses honestly.

## 1. Shared setup

- [ ] 1.1 Inspect both branch heads, local edits, active OpenSpecs, existing recipes, workers and artifacts. Map reuse and preserve A3, reserved families and running jobs.
- [ ] 1.2 Inventory installed tasks, simulator/runtime versions, assets and devices. Record available quotas, campaign limits, storage headroom, splits, metrics, stop rules and private artifact paths.
- [ ] 1.3 Define task, controller, observation, action and success mappings. Test seeded resets and bounded actions on Franka reach and lift with a small fixture.
- [ ] 1.4 Compose selectable reach, lift, pick-and-place and stack recipes. Check native parity or document custom semantics, camera access and live visualization.

## 2. State-based RL

- [ ] 2.1 Reproduce upstream Franka lift and reach controls with paired evaluation conditions and retain commands and baseline metrics.
- [ ] 2.2 Verify vector reset, termination, timeout, action scaling, normalization, GPU placement, GAE and replay with focused tests. Fix reusable gaps.
- [ ] 2.3 Train PPO, TD3 and SAC on reach and lift. Verify checkpoint resume through an actual subsequent update, export and independent evaluation for each.
- [ ] 2.4 Extend all three to pick-and-place and stacking. Compare success, return, transitions, time, memory and throughput. Confirm leaders across three training seeds and at least 100 held-out episodes per seed.
- [ ] 2.5 Register qualified teachers with task-specific evidence. Report missed targets and first failure stages.
- [ ] 2.6 Add drawer and Factory peg, gear and nut recipes. Verify reset, step and native scoring, then train and evaluate compatible RL references.

## 3. Experience creation

- [ ] 3.1 Reproduce upstream Franka Mimic stack annotation, generation, BC-RNN training and closed-loop evaluation. Test automated scripted seed conversion independently.
- [ ] 3.2 Connect scripted, Mimic, imported and corrective data to the existing recorder or reader. Preserve timing, source, success, privileged labels and recovery boundaries.
- [ ] 3.3 Record each qualified PPO, TD3 and SAC teacher with synchronized external and wrist views where available. Report attempts, rejected episodes and teacher success.
- [ ] 3.4 Test decoded replay, controller round trips, terminal masks, split isolation, normalization and privileged-input exclusion. Publish a verified pilot and 500-success lift reference, then pick-and-place.

## 4. Visual learning

- [ ] 4.1 Prepare installed offline readers and evaluation from a small verified fixture. Verify state BC, state ACT and RGB ACT training, resume, export and live scoring.
- [ ] 4.2 Run ACT and upstream SmolVLA on verified Franka demonstrations. Compare native SmolVLA on matched inputs, preprocessing, exposure and rollout conditions.
- [ ] 4.3 Compare NexuWAM action-only and joint supervision with matched controls and a copy-last forecast baseline. Evaluate regression, diffusion and flow experts after the control works.
- [ ] 4.4 Score held-out lift and pick-and-place, diagnose first divergence and manipulation stages, and confirm leading runs per design. Retain curves and synchronized videos.

## 5. Data experiments and transfer

- [ ] 5.1 Build the nested 25–5,000 demonstration study and compare matched exposure on a working visual baseline.
- [ ] 5.2 Run the eight fixed-count diversity conditions, including recovery, with independent layout families.
- [ ] 5.3 Run the seven matched teacher comparisons. Record source quality, exclusions and mixture weights.
- [ ] 5.4 Confirm informative contrasts with SmolVLA and NexuWAM. Retest the strongest supported intervention against unchanged SO-101 controls without consuming reserved tests.

## 6. Larger Isaac benchmarks

- [ ] 6.1 Reproduce a compatible upstream RoboLab policy, map cameras and actions, evaluate a compatible NexuML actor and document training reward and collection support.
- [ ] 6.2 Verify G1 Factory assets and demonstration schema. Reproduce upstream fine-tuning and closed-loop scoring with the whole-body controller.
- [ ] 6.3 Bind compatible SmolVLA and NexuWAM policies to G1 Factory, train and evaluate. Report task coverage and any concrete incompatibility.

## 7. Verification and handoff

- [ ] 7.1 Run affected tests in both repositories, including installed offline and native Isaac paths, existing SO-101 regressions and optional dependency isolation.
- [ ] 7.2 Verify the short operator workflow covering collection, training, resume, export, live viewing, playback and scoring. Reproduce one successful result on a second machine.
- [ ] 7.3 Verify retained manifests, hashes, reloads, reports, references and commands. Remove only redundant campaign-owned scratch after verification.
- [ ] 7.4 Validate this change strictly. Summarize measured results, negative findings, blocked work, costs and reproducible commands. Leave merge and archive to the owner.
