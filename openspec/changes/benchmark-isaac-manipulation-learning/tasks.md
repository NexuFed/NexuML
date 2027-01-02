# Tasks

Use design sections 1–9 for experiment conditions and budgets. After 1.1–1.2 start the five workstreams in design §2 concurrently, including 6.1, 6.4 and 8.1. Begin §8 catalog work before multi-task fits. Finish §7 after evidence from §§8–9. Run independent tasks as inputs become available. Link evidence to each completed item. Keep blocked work open and report measured misses honestly.

## 1. Shared setup

- [ ] 1.1 Inspect both branch heads, local edits, active OpenSpecs, existing recipes, workers and artifacts. Map reuse and preserve A3, reserved families and running jobs.
- [ ] 1.2 Inventory installed tasks, simulator/runtime versions, assets and devices. Record available quotas, campaign limits, storage headroom, splits, metrics, stop rules and private artifact paths.
- [ ] 1.3 Define task, controller, observation, action and success mappings. Test seeded resets and bounded actions on Franka reach and lift with a small fixture.
- [ ] 1.4 Compose selectable reach, lift, pick-and-place and stack recipes. Check native parity or document custom semantics, camera access and live visualization.

- [ ] 1.5 Verify optional Arena and 3.1 installations separately from the current stack. Record task, scene, solver and camera compatibility and retest existing Isaac workflows.

## 2. State-based RL

- [ ] 2.1 Reproduce upstream Franka lift and reach controls with paired evaluation conditions and retain commands and baseline metrics.
- [ ] 2.2 Verify vector reset, termination, timeout, action scaling, normalization, GPU placement, GAE and replay with focused tests. Fix reusable gaps.
- [ ] 2.3 Train PPO, TD3 and SAC on reach and lift. Verify checkpoint resume through an actual subsequent update, export and independent evaluation for each.
- [ ] 2.4 Extend all three to pick-and-place and stacking. Compare success, return, transitions, time, memory and throughput. Confirm leaders across three training seeds and at least 100 held-out episodes per seed.
- [ ] 2.5 Register qualified teachers with task-specific evidence. Report missed targets and first failure stages.
- [ ] 2.6 Add drawer and Factory peg, gear and nut recipes. Verify reset, step and native scoring, then train and evaluate compatible RL references.

- [ ] 2.7 Compare independent and shared task-conditioned PPO, TD3 and SAC under uniform and curriculum schedules on the task groups in design §8. Include push and document any unsupported combinations.

## 3. Experience creation

- [ ] 3.1 Reproduce upstream Franka Mimic stack annotation, generation, BC-RNN training and closed-loop evaluation. Test automated scripted seed conversion independently.
- [ ] 3.2 Connect scripted, Mimic, imported and corrective data to the existing recorder or reader. Preserve timing, source, success, privileged labels and recovery boundaries.
- [ ] 3.3 Record each qualified PPO, TD3 and SAC teacher with synchronized external and wrist views where available. Report attempts, rejected episodes and teacher success.
- [ ] 3.4 Test decoded replay, controller round trips, terminal masks, split isolation, normalization and privileged-input exclusion. Publish a verified pilot and 500-success lift reference, then pick-and-place.

- [ ] 3.5 Verify Lightwheel HDF5 ingestion, LeRobot conversion, frame alignment, source identity and matched replay. Record mixed-task episodes and preserve instructions, boundaries and task-specific labels.

## 4. Visual learning

- [ ] 4.1 Prepare installed offline readers and evaluation from a small verified fixture. Verify state BC, state ACT and RGB ACT training, resume, export and live scoring.
- [ ] 4.2 Run ACT and upstream SmolVLA on verified Franka demonstrations. Compare native SmolVLA on matched inputs, preprocessing, exposure and rollout conditions.
- [ ] 4.3 Compare NexuWAM action-only and joint supervision with matched controls and a copy-last forecast baseline. Evaluate regression, diffusion and flow experts after the control works.
- [ ] 4.4 Score held-out lift and pick-and-place, diagnose first divergence and manipulation stages, and confirm leading runs per design. Retain curves and synchronized videos.

- [ ] 4.5 Fit and evaluate multi-task ACT, SmolVLA, LaWAM and NexuWAM using the unified workflow. Verify task selection, temporal eligibility, conditioning and exported task coverage.

## 5. Data experiments and transfer

- [ ] 5.1 Build the nested 25–5,000 demonstration study and compare matched exposure on a working visual baseline.
- [ ] 5.2 Run the eight fixed-count diversity conditions, including recovery, with independent layout families.
- [ ] 5.3 Run the seven matched teacher comparisons. Record source quality, exclusions and mixture weights.
- [ ] 5.4 Confirm informative contrasts with SmolVLA and NexuWAM. Retest the strongest supported intervention against unchanged SO-101 controls without consuming reserved tests.

- [ ] 5.5 Run the six heterogeneous object and goal conditions in design §8 with matched task frequencies. Compare imported and generated data where compatible.

## 6. Isaac benchmark suites

- [ ] 6.1 Reproduce a compatible upstream RoboLab policy, map cameras and actions, evaluate a compatible NexuML actor and document training reward and collection support.
- [ ] 6.2 Verify G1 Factory assets and demonstration schema. Reproduce upstream fine-tuning and closed-loop scoring with the whole-body controller.
- [ ] 6.3 Bind compatible SmolVLA and NexuWAM policies to G1 Factory, train and evaluate. Report task coverage and any concrete incompatibility.

- [ ] 6.4 Inventory Lightwheel assets and released pairs. Reproduce one Lightwheel-LIBERO task, then train and score a compatible multi-task subset. Extend to Lightwheel-RoboCasa and record coverage separately.
- [ ] 6.5 Extend RoboLab to a named multi-task panel with per-task and stage diagnostics. Separate pose, lighting and compatible cross-suite tests from native scores.

## 7. Verification and handoff

- [ ] 7.1 Run affected tests in both repositories, including installed offline and native Isaac paths, existing SO-101 regressions and optional dependency isolation.
- [ ] 7.2 Verify the short operator workflow covering collection, training, resume, export, live viewing, playback and scoring. Reproduce one successful result on a second machine.
- [ ] 7.3 Verify retained manifests, hashes, reloads, reports, references and commands. Remove only redundant campaign-owned scratch after verification.
- [ ] 7.4 Validate this change strictly. Summarize measured results, negative findings, blocked work, costs and reproducible commands. Leave merge and archive to the owner.
- [ ] 7.5 Test partial resets, replay and advantage boundaries, instruction consistency, normalization, sampler resume, per-task export and evaluation across installed workflows.

## 8. Task sampling and curriculum

- [ ] 8.1 Reuse the unified catalog and sampler. Define compatibility groups, conditioning, task identities and evaluation-only membership. Verify a fixed-task regression.
- [ ] 8.2 Demonstrate different worlds and per-episode MDP2 selection on a supported scene. Check selective resets, same-episode stage sequencing and unchanged continuing rows.
- [ ] 8.3 Exercise IsaacContrib-TableTop-PickPlace-Franka mesh and goal variation. Verify scene reuse and compare throughput and memory against fixed resets.
- [ ] 8.4 Test seeded uniform, weighted, mixed, sequential, curriculum and success-adaptive schedules online and offline. Verify exposure, coverage, training-only feedback and continuation.

## 9. Cross-task transfer and generalization

- [ ] 9.1 Run the task-count scaling study in design §8 under both budget regimes. Report actual exposures and resource-limited points.
- [ ] 9.2 Evaluate held-out scenes, objects and tasks before and after bounded few-shot adaptation. Verify instruction sensitivity on matched scenes.
- [ ] 9.3 Compare per-task gains, negative transfer and sequential forgetting against independent controls. Report macro and worst-task success, uncertainty and separate forecast results.
