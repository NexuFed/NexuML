# Robotics merge review

**Decision on 2026-12-17 — hold for software and operator readiness.** This is a focused review of the workflow from scenario construction through exported-policy use. It covers source, CI logs, documentation, recorded evidence and an isolated suite-selection probe. No new GPU runs or human walkthroughs were performed in this review.

| Repository | Reviewed revision | Working branch |
| --- | --- | --- |
| NexuML | [76f9f8cc](https://github.com/NexuFed/NexuML/tree/76f9f8cc) | `rg/clean_robotics` |
| NexuLibrary | [29310e2c](https://github.com/NexuFed/NexuLibrary/tree/29310e2c) | `cleanup/nex-212-library-configs` |
| NexuMLTutorial | [c81ed95a](https://github.com/NexuFed/NexuMLTutorial/tree/c81ed95a) | `rg/robotics` |

## Findings

### 1. Both Studio installations fail before startup — 14.1

The [tool](https://github.com/NexuFed/NexuML/actions/runs/50013135980/job/154184449394) and [project](https://github.com/NexuFed/NexuML/actions/runs/50013135980/job/154184449526) jobs install a wheel with [`[api]`](https://github.com/NexuFed/NexuML/blob/76f9f8cc/scripts/studio-test-runtime.py#L54). [The package](https://github.com/NexuFed/NexuML/blob/76f9f8cc/pyproject.toml#L81-L87) provides `studio`. Both logs report the absent extra and missing server dependencies. Exercise the real published extra in both clean environments. Do not mask failures with the development environment.

### 2. Shell state changes the experiment — 14.2 and 14.3

A Python syntax-tree scan of `configs/robotics` and `src/nexulibrary/robotics` found 37 distinct robot-specific variable names (29 SO-101, eight G1). Fourteen appear in 17 reads across nine reusable modules. These are configuration inputs hidden from callers.

| Reusable module | Inputs to make explicit |
| --- | --- |
| [evaluation/manipulation.py](https://github.com/NexuFed/NexuLibrary/blob/29310e2c/src/nexulibrary/robotics/evaluation/manipulation.py#L255-L286) | Suite selection |
| [tasks/lift_variants.py](https://github.com/NexuFed/NexuLibrary/blob/29310e2c/src/nexulibrary/robotics/tasks/lift_variants.py#L39) and [tasks/pick_lift_spaced.py](https://github.com/NexuFed/NexuLibrary/blob/29310e2c/src/nexulibrary/robotics/tasks/pick_lift_spaced.py#L35-L38) | Task variant, view and image size |
| [training/imitation.py](https://github.com/NexuFed/NexuLibrary/blob/29310e2c/src/nexulibrary/robotics/training/imitation.py#L35-L49) and [training/world_action.py](https://github.com/NexuFed/NexuLibrary/blob/29310e2c/src/nexulibrary/robotics/training/world_action.py#L20) | Horizon, stride, lift weights and calibration |
| [models/act.py](https://github.com/NexuFed/NexuLibrary/blob/29310e2c/src/nexulibrary/robotics/models/act.py#L128-L156) and [models/smolvla/model.py](https://github.com/NexuFed/NexuLibrary/blob/29310e2c/src/nexulibrary/robotics/models/smolvla/model.py#L192-L193) | Dataset, run and pretrained model paths |
| [models/lewam/model.py](https://github.com/NexuFed/NexuLibrary/blob/29310e2c/src/nexulibrary/robotics/models/lewam/model.py#L247-L268) and [models/cosmo/model.py](https://github.com/NexuFed/NexuLibrary/blob/29310e2c/src/nexulibrary/robotics/models/cosmo/model.py#L348-L350) | Dataset, capacity, model and view paths |

With the current `select_suite` function, real `SPACED_SUITES` and stand-ins for the config objects, an unset selector produced starts 10300–10349. Setting only `NEXUML_SO101_SUITE=validation` produced 9000–9049. Both reported 50 episodes. A leftover variable can therefore change which results are collected. [Joint reach](https://github.com/NexuFed/NexuLibrary/blob/29310e2c/configs/robotics/so101/joint_reach/evaluation.py) defaults to legacy instead. [G1 locomotion](https://github.com/NexuFed/NexuLibrary/blob/29310e2c/configs/robotics/unitree_g1/locomotion/evaluation.py) also selects inputs from the shell.

Have the scenario pass the choice explicitly, for example `select_suite(spec, suite="validation", suites=SPACED_SUITES)`. The builder owns the seed definitions. Each call must produce independent settings, including fresh factory arguments. Keep reserved starts explicit and historical suite IDs stable. Cover clean shells and hostile inherited values in regression tests. Include a small guard against reintroducing robot-specific reads in reusable code.

### 3. A late override can relabel a benchmark — 14.3

[Scenario loading](https://github.com/NexuFed/NexuML/blob/76f9f8cc/src/nexuml/core/scenario_loader.py#L168-L203) calls `scenario()` before [evaluation overrides](https://github.com/NexuFed/NexuML/blob/76f9f8cc/src/nexuml/cli/main.py#L872-L900). The [Arena definition](https://github.com/NexuFed/NexuML/blob/76f9f8cc/library/src/nexuml_library/evaluation/arena.py#L310-L319) stores `suite` separately from conditions and revision. Setting just `interaction.evaluation_environment.suite` cannot select validation. Prevent misleading label-only changes. Test the actual condition map and effective episode count. Apply the same rule to the [ACT training window](https://github.com/NexuFed/NexuLibrary/blob/29310e2c/src/nexulibrary/robotics/models/act.py#L145-L156) and camera geometry. Reuse typed builders and existing configuration mechanisms per [D10](design.md#d10-scenario-inputs-and-the-merge-decision).

### 4. The suggested command can finish with zero episodes — 14.4

[Training output](https://github.com/NexuFed/NexuML/blob/76f9f8cc/src/nexuml/cli/main.py#L438-L450) suggests a bare package evaluation. [Isaac PPO](https://github.com/NexuFed/NexuML/blob/76f9f8cc/library/src/nexuml_library/reinforcement/isaaclab.py#L40) and [ACT](https://github.com/NexuFed/NexuLibrary/blob/29310e2c/src/nexulibrary/robotics/models/act.py#L185) set zero episodes. With no evaluation scenario, the [evaluator](https://github.com/NexuFed/NexuML/blob/76f9f8cc/src/nexuml/evaluation/policy.py#L166-L173) can return empty metrics and the [CLI](https://github.com/NexuFed/NexuML/blob/76f9f8cc/src/nexuml/cli/main.py#L1029-L1053) still announces completion. Preserve disabled evaluation during training. Test the suggested commands against an actual export. Require a named, nonempty score and a separate playable development command for supported recipes. Keep generic NexuML free of private path guesses.

### 5. Runtime compatibility assumptions need evidence — 14.5

[Viser](https://github.com/NexuFed/NexuML/blob/76f9f8cc/library/src/nexuml_library/environments/_isaaclab_viser.py#L19-L138) checks exact versions and vendor file digests around private APIs. [Shared Arena setup](https://github.com/NexuFed/NexuML/blob/76f9f8cc/library/src/nexuml_library/evaluation/arena.py#L289-L305) requires specific Lab/Sim families and cuRobo and reports an SO-101 error even for other tasks. Identify which upstream constraints are real. Prefer lock and CI verification for tested combinations, narrow runtime capability checks for actual incompatibilities and task-specific checks at the owning integration. Preserve justified safety checks, provenance and negative tests.

### 6. The operator path is only partly demonstrated — 15.1 through 15.6

The [tutorial](https://github.com/NexuFed/NexuMLTutorial/blob/c81ed95a/tutorials/13_so101_arena_policy.md#L110-L158) requires manual report discovery. Its Viser example changes continuous goals to three legacy poses and stops after 120 unpaced ticks. The [ACT example](https://github.com/NexuFed/NexuLibrary/blob/29310e2c/configs/robotics/README.md#separated-lift) ends with headless playback. [Worker browser evidence](viewing-results.md) leaves the external private route unverified. Document the intended starts and provide paced playback that lasts long enough to connect. Prove a laptop user can see the full behavior, find the correct run and distinguish a failed attempt from a skipped evaluation.

## Required workflows

| Robot | Model and training | Task | Evidence for this merge |
| --- | --- | --- | --- |
| SO-101 | MLP with PPO, SAC and TD3, one run per algorithm | Continuous joint reach | Demonstrate successful reach for each |
| SO-101 | Visual actor with PPO | Separated cube lift | Demonstrate successful lift without privileged actor observations |
| SO-101 | ACT with offline imitation | Separated cube lift | Demonstrate successful lift from cameras and joints |
| SO-101 | Diffusion Policy with offline imitation | Separated cube lift | Run and report actual outcomes |
| SO-101 | SmolVLA with supervised fine-tuning | Separated cube lift | Run and report actual outcomes |
| Unitree G1 | MLP with PPO | Velocity following | Run and report native metrics and falls |

These are eight workflow checks. For the first five workflows require an observed task success and an independent score with at least one success from the same package. Record both sets of starts separately. A bounded run must still update weights and execute complete episodes. Neither establishes new D9 qualification. Keep other maintained paths covered by regressions. Publish limitations for Ray Train, human intervention, WAM dependencies and unsupported playback such as G1 Apple-to-Plate. A single remote GPU suffices for the required remote demonstration.

## Operator evidence

1. Start clean with the shared lock. Explain private access, compatible checkouts, assets, data generation or retrieval, approximate compute and minimum hardware. Keep a standalone public example runnable. Use independent run directories. No hidden shell setup or agent-owned cache.
2. Show how to train, interrupt and resume, identify the resulting checkpoint and export, then reload the package without training data or an online teacher. Keep offline fitting simulator-free.
3. Run `nexuml play` with Viser and real-time pacing on a development start. Explain how to forward the actual worker's loopback port and stop the session. Give the user time to connect. Verify task behavior, resets and cleanup.
4. Run `nexuml evaluate` separately, headless and with read-only `--watch`. Use Arena for the compatible arm tasks and native Isaac metrics for G1 velocity. Check seeded outcomes and package digests. Never infer a score from playback.
5. Link the run and its `evaluation-episodes.json` directly. Explain the [default local MLflow store](https://github.com/NexuFed/NexuLibrary/blob/29310e2c/src/nexulibrary/robotics/tracking.py), artifact location, persistent storage on remote workers and optional tracking server. For Arena, recover native condition records and any captured media. State which episodes were actually recorded.
6. In [acceptance.md](acceptance.md), link commands, revisions, lock, input identity, checkpoint, exported policy digest, run, measured outcomes, viewer evidence and open limitations per workflow. Reuse existing reports. The implementer owns fixes and tests. A second operator verifies the quickstart. An independent reviewer checks the final diff and evidence before recommending a merge. Pending human evidence stays pending.

## Optional pick-and-place

Start only after §§14–15 and the associated review are complete. Reuse [SO-101 region placement](https://github.com/NexuFed/NexuLibrary/tree/29310e2c/configs/robotics/so101/pick_place) with camera ACT and `camera_evaluation.py`. Use the existing collection and [placement recipes](https://github.com/NexuFed/NexuLibrary/blob/29310e2c/configs/robotics/README.md#region-and-tray-placement). Demonstrate a continuous grasp, lift, transport, release and 0.5 s of settling in the marked table region. Include a human-speed viewing command and the independent Arena result in MLflow. Record failures honestly. Keep physical tray placement separate. Only D9 evidence can close §§12.6–12.7.

## Follow-up review

1. `cf2f1df2` exercises the published Studio extra. Both fresh local
   installs started and shut down. Both hosted package modes passed on
   [`f702a01f`](https://github.com/NexuFed/NexuML/actions/runs/50046859946),
   including the packaged browser checks.
2. Executable SO-101 and G1 recipes now declare their inputs in Python,
   including the public cloning example. Regression coverage checks hostile
   inherited values, worker reconstruction, independent suite builds and
   resolved dataset/action windows.
3. Independent review found that a nested override could still change Arena
   conditions or factory arguments under the original suite identity, and
   that some lift branches ignored explicit inputs. Both now reject those
   changes at the supported entry point. The Arena tests exercise the real
   CLI with an exported package.
4. Training receipt commands identify the resume checkpoint and playback
   package and explain when the matching scoring recipe is needed.
   Explicit zero-budget scoring exits before opening a runtime or logger.
5. Shared Arena setup retains provenance but no longer requires particular
   SO-101 dependencies. The spectator retains documented private lifecycle
   guards. A native visual PPO failure exposed a dropped action verifier;
   the revised builder changes observation bindings without discarding it.
6. The tutorial uses the shared runtime and published robotics quickstart.
   Native scores, separate paced playback and download receipts are linked
   from [acceptance](acceptance.md#operator-receipts). The laptop and second
   operator still need to run the documented checks.

The independent reviewer checked the core and private code changes and
tutorial diffs, verified the follow-up fixes statically, and withdrew the
historical-link concern after the committed document was verified. The
CartPole Ray path now points to the package its initial fit actually creates,
and the local continuation uses its own export. The review does not supply
runtime or human verification.

## Additional readiness review

- **Suite reselection:** `select_suite()` used to overwrite its input and
  retain earlier revision suffixes or perturbations. It now selects on an
  independent copy, derives a new revision from the task revision and
  resets the perturbation before applying the selected suite. Tests reuse
  the same input and reselect from validation and lateral results; they
  check the exact revision, conditions, perturbation and episode count.
- **Action-window ownership:** the six affected camera scoring recipes no
  longer accept `horizon` or `replan_stride`. Training still resolves both
  with the dataset windows. `play` and `evaluate` restore the exported
  policy; the scoring recipe chooses the compatible task and starts.
- **Early returns:** stack paraphrases are checked before visual PPO,
  asymmetric state and WAM construction. Paired-stack playback order is
  also checked before building its benchmark.
- **Walkthroughs:** maintained files cover joint PPO and ACT without
  source substitution. The joint training recipe authorizes its spectator
  for playback only; the user still opts in with `--viewer viser`. The
  quickstart separates bounded fits, successful training configurations
  and archived policy demonstrations.

## Final handoff review

The independent review checked the executable diffs through NexuML
`2453ebc9`, NexuLibrary `88a2b4f` and the committed NexuMLTutorial
`e97e183`. It found that the printed joint-reach playback command loaded
the evaluation recipe's fixed-goal playback environment. The development
recipe in [NexuLibrary `a3a23f0`](https://github.com/NexuFed/NexuLibrary/commit/a3a23f0)
now applies the existing continuous-goal configuration to
playback. Arena still owns the three independent development starts,
and explicit legacy playback keeps the three original poses. The
regression resolves the recipe named by the training handoff and checks
the effective reset configuration and the unchanged Arena suite.
The regression failed before the fix and passed afterward. NexuLibrary
passed 338 robotics tests (29 skipped) and lint passed on the changed files.
The NexuML scenario loader, playback and evaluation CLI selection passed
121 tests. All 31 tutorial tests passed against an installed wheel built
from the committed tutorial revision.

The [final executable NexuML revision passed hosted CI](https://github.com/NexuFed/NexuML/actions/runs/50410644264).
The [operator checks](acceptance.md#remaining-human-checks) still require
private ika laptop access and an unaided second operator. Keep the merge
on hold and leave the D9, common Ray runtime, unpublished WAM, live
intervention and G1 learned-policy work open.
