# Implementation and verification

## Starting point

The branch heads below matched their remote branches before implementation.
NexuML has an untracked `lerobot_lance`; NexuLibrary has local edits in
`configs/README.md` and `configs/robotics/WORKSTATION.md` plus an untracked
`.vscode/`. The tutorial checkout is behind its remote and has local README,
VS Code, devcontainer and test work. The remote tutorial ref is the baseline.

- NexuML `rg/clean_robotics`: `f40416ba424ad5e7628ef20a4a922539baa06009`
- NexuLibrary `cleanup/nex-212-library-configs`: `30d16b58db888ccee37ce92deb028362b5ae3813`
- NexuMLTutorial `rg/robotics`: `e97e183367edf7b5ade4b1ca6781cee516c4e0b6`

Keep the [episodic acceptance](../2026-12-22-add-episodic-physical-ai-learning-workflows/acceptance.md)
and NexuLibrary `add-so101-multitask-vla` requirements active. Preserve explicit
scenario paths and parameters, `export-dataset`, `--trainer-checkpoint`,
standalone export and explicit play/evaluate bindings. Keep the saved
`LeRobotACT`, `LeRobotDiffusion`, `SO101SmolVLA` and `SO101Multitask` component
identities and the legacy SO-101 task factories already covered by
`test_so101_placement.py` and `test_so101_arena.py`.

## Sequence

1. **§§1–2, NexuLibrary and public reader where needed:** Pin existing packages
   and regression behavior. Reuse retained splits, temporal offsets, and native
   statistics. Select training windows by prompt independently of the rollout
   catalog. Compare old pooled and new specialist exports on the same starts.
2. **§3, public library and NexuLibrary:** Move shared ACT/Diffusion build and
   runtime behavior, then reuse the compatible parts in SmolVLA. Review the
   existing pretrained loader and chunk/learner assembly before extracting
   behavior. Check native loss, masks, continuation and export parity. Record
   WAM stages and access limits against actual artifacts.
3. **§4, NexuML with NexuLibrary bindings:** Compose collection and the existing
   converter, add named-run checkpoint resolution and use trusted installed
   evaluation defaults. Keep the older explicit commands. Verify failure
   paths and independent package-based evaluation.
4. **§5, all repos:** Verify task families, update the workstation guide and
   tutorial consumers, run installed-package checks and report each task/model
   at its evidenced level. Keep laptop and second-operator checks open until
   performed.

## Regression baseline

- NexuLibrary task and evaluation selection: 94 passed, 14 simulator skips
  under the existing shared robotics interpreter.
- Retained ACT, Diffusion, SAC, TD3 and G1 exports:
  `/mnt/juicefs/NexuML/experiments/robotics-d11.hlfZOo`.
- Retained pooled SmolVLA dataset and exports:
  `/mnt/juicefs/NexuML/experiments/so101-multitask.Gfdqed`.
- Joint PPO package: `robotics-scratch-archive.iBvIoO/robotics-d11.iRnBtG/joint/policy`
  under the same experiments root. The local `/tmp` copy was unavailable.
- Baseline contracts, package digests, normalization/language buffer digests
  and six decoded ticks are in `baseline-policy-parity.jsonl` under
  `/mnt/juicefs/NexuML/experiments/composable-smolvla.jCMX3d`. The probe used
  zero observations and sampler seed 73; it checks reload, not physical success.

## Development checks

- Candidate selection tests failed before implementation for each requested
  subset and for unseen prompts. They now pass, including reordered indices,
  masks, selective resets, held-out split leakage checks and rejected prompts.
- The legacy sampler reproduced 8/8/4/4 windows. The new push-only fit selected
  four windows from two available push parents and retained 867 test windows.
  MLflow run `9bb074dcc4f7473e88726d725fb22e06` recorded two push windows at
  each of two optimizer steps. Normalization uses selected training episodes;
  the push-only gripper targets were constant. Native closed-loop Arena
  scored this export and the archived pooled export on the same starts
  166–168: **0/3 per instruction for both**, including the three unseen tasks.
  The eight native runs and logs are under the same experiment root.
- The first `nexuml collect` run kept ten raw push attempts and finalized
  a Lance dataset with one successful training episode, two held-out
  attempts and 298 frames. Collection and conversion both ran through the
  standard command. The held-out attempts were retained regardless of outcome.
- Native ACT/Diffusion fit, continuation, masking and export regression passed
  in the 105-test reinforcement/LeRobot selection. The CLI regression selection
  passed 195 tests. NexuLibrary robotics passed 346 (29 skipped) before the
  final recipe additions; the subsequent scenario/benchmark selection passed
  113 (14 skipped). The tutorial consumer passed 31 against built packages.
- All four wheels built. The public model definitions imported from an
  isolated wheel target with neither private NexuLibrary nor Isaac imported.
- The [model-by-task evidence](https://github.com/NexuFed/NexuLibrary/blob/cleanup/nex-212-library-configs/reports/robotics/so101/multitask-development.md#status-by-task-and-model)
  records the five physical conditions. No D9 outcome was promoted.
- The new camera ACT push recipe trained directly from the collected dataset,
  resumed 2→4 steps by run directory and kept the original export. That
  original package completed three paced Viser episodes (360 ticks) and
  scored **0/3** headless in MLflow `f91809d051fe4decb683eebbf60a62d6`.
  This is automated worker evidence. The laptop and unaided walkthrough are
  still open. Lightning restored optimizer state and warned that a resumed
  partial epoch may change dataloader order.
- The archived package probe matched decoded actions, contracts, buffer
  digests and package identities exactly after the refactor. The seven-test
  off-policy suite verified replay ownership, sampling and continuation for
  SAC/TD3; the reinforcement suite exercised on-policy collection.
- Standard collection with ten attempts per task finalized the four-task
  cohort: 8 region, 3 push, 8 forward-stack and 8 reverse-stack training
  episodes; all eight held-out episodes and all 40 raw attempts were retained.
  The separated-lift recipe also collected and finalized 3 train and 2 test
  episodes. Duplicate file, reset group, parent and trajectory tests passed.
- Isolated wheel targets plus archived recipes from NexuLibrary `2c1967d`
  reproduced push collection and two ACT steps, three paced playback
  episodes, 0/3 independent Arena successes (MLflow
  `02f0352342a748acb462da94874808ee`), and a named continuation to step 4
  (`2a6863ec17d64d19a4a704f25f20eb20`). The installed PPO smoke used no
  recordings and completed 32 steps; the source-checkout run resumed
  32→64 steps and scored 0/3 (`2bf90c96bcbd49a29fd0a5638cdd21f1`). This
  state PPO consumes privileged simulation object state.
- The compiled named-input Transformers test matched local BERT. The
  private pretrained route also emitted embeddings from cached AST, a local
  ViT and the existing timm ResNet path. No new dependency was added.
  The rebuilt public wheel refused an empty-cache default load; explicit
  opt-in fetched public `tiny-random-bert`. Its two-input forward output
  matched the subsequent cache-only load exactly.
- Installed public Franka Reach completed 40 PPO steps in a bounded native
  fit. G1 tracking failed before rollout: the locked Lab runtime does not
  contain `motion_tracking`; the historical staged module remains research
  evidence. G1 IK-Abs and Apple-to-Plate use different action contracts.
- NexuML `ruff check`, `ruff format --check` and full `ty check` passed with
  the CI-like Python 3.12 environment. The private repo passed full Ruff lint
  and focused type checks; unrelated files have existing formatting drift.
  The independent source review did not have shell access; native runs
  and diff checks were performed separately.

## Expanded scope at `1dd9727`

The upstream OpenSpec expansion adds private model composition, physical
normalization, native FLUX and Cosmos Edge, embodiment transfer, and training
phases. Those sections have separate acceptance criteria. Start with the
SO-101 contract: the new shared-catalog recipe now keeps binary gripper
targets in the native signed range while calculating the other statistics
from selected training parents. Near-constant and constant jaw examples
exercise compiled decoding in tests. Historical checkpoint statistics remain
the default when reloading earlier recipes. Full normalization variants and
transfer remain open. Next build and compare private heads on a common view,
then verify the native model and embodiment prerequisites before claiming
those training paths. No qualification or operator check was promoted.

- New pooled SmolVLA run `884ac285c3c94f0ebd1b4e76cc5798c1` fitted two
  optimizer steps on the fresh four-task capture. Across those steps it
  consumed one region and three push windows, zero stack windows. A task in
  the sampled cohort is not necessarily observed before a short run stops;
  the CLI reports selected tasks and MLflow retains the observed counts.
- The G1 locomotion export completed all three development episodes with
  the documented GR00T with-hand USD, MLflow `84aac42987394434b368bd83ef428af7`.
  This velocity run does not expose a task-success count. It rejects the
  handless motion-tracking USD; the two bindings are intentionally distinct.
- Standard strict selective loading now checks selected tensor names,
  shapes, dtypes and conflicts among tied parameters before mutation.
  Excluded state keeps its initialization. Semantic embodiment compatibility,
  group inventories and phase lineage remain separate open work.
- [FLUX upstream notes](https://huggingface.co/docs/lerobot/en/flux3) and
  [Cosmos3 upstream notes](https://huggingface.co/docs/lerobot/en/cosmos3)
  were checked against the shared LeRobot 0.7.1 installation. Both packages
  import; NATTEN and PEFT are absent. The FLUX text encoder request returned
  401 without a credential available to this process; the prior authenticated
  403 remains the latest authenticated result. The public Edge base and
  LIBERO metadata returned 200, with about 9.14 GB each of weights.
  Base `35d07f7f5ebedc020125dd06e87eee47109276ed` and LIBERO
  `9d4de4350e416c12babc9a42db01ab0c5df9f82f` were inspected without fetching
  weights. Existing SO-101 recordings are neither native FLUX 30 Hz data nor
  a validated Edge embodiment view. No native fit, permission change or
  dependency install was performed. Context7 returned a quota error;
  API checks used installed source and upstream docs.
- Private `models/action_heads` and `models/encoders` register ordinary
  NexuML layers; the common push recipe declares a frozen shared ResNet-18,
  a state projection and one head. Native LeRobot ACT/Diffusion and SmolVLA
  retain their own processors and samplers. The new flow head reuses the
  public linear-path primitive. All four wheels built at NexuML `5d0ec6c6`,
  NexuLibrary `e6da660` and tutorial `8e531e6`; private heads and their encoder
  were present only in the private wheel. Public model imports did not
  import NexuLibrary or Isaac. All 31 tutorial tests passed against the
  built public and tutorial targets.
- The new heads passed eight tests for one-tick and multi-tick windows,
  padded-target invariance, finite gradients, empty supervision, known
  flow velocity and DDIM noise and reverse-step parity. The public
  export/flow test selection passed 37 (one skipped).
- Each private head reached two optimizer steps and resumed to four on the
  same push capture. All 120 pretrained encoder tensors, including running
  buffers, matched initialization and the first export; the head and state
  projection updated. Standalone export reproduced eight decoded actions
  exactly under seed 73 for all three heads. Regression and diffusion each
  scored 0/3 on Arena development starts. After two interrupted retries,
  flow matching completed the same three starts and also scored 0/3
  (`77e2f790c1234d70be7730726a387db5`). Each policy completed 360 paced
  Viser ticks over three episodes.
  The [private evidence record](https://github.com/NexuFed/NexuLibrary/blob/cleanup/nex-212-library-configs/reports/robotics/so101/multitask-development.md#private-head-comparison-on-recorded-push)
  records fit/evaluation evidence, parameter counts, CPU/GPU replanning
  latency and peak Torch allocation. All three overfit the same two
  synthetic chunks in the unit test; that test does not demonstrate learning
  from the recorded push episode.
- A portable encoder reload test removes the original weight file. Native
  ACT and Diffusion tests remove the recording after exporting, check decoded
  current-code reload and verify that an explicitly frozen parameter remains
  frozen on resume.
- The signed-jaw pooled actor completed 480 paced Viser ticks but the
  all-task evaluation stopped after the 0/3 region result. The installed
  12-step repeat reached fit startup with worker-local model copies, then
  exited 137 without a new checkpoint. The local cgroup recorded additional
  OOM kills during the run window. The ika workstation has a 20 GiB GPU and
  48 GiB pod memory limit; the current image has no LeRobot, PyAV or
  LeRobot-Lance installation. Its SeaweedFS mount is `/mnt/persistent`;
  it does not mount the original JuiceFS recording and model paths.
- The official AlohaMini 2 Pro URDF at `a8ebf772ee206d682412a01da23e25f917d5c107`
   contains 18 movable joints: seven per arm including its gripper, three mobile
   base axes and one lift. All 26 mesh references resolved after rewriting local
   paths. The Isaac URDF converter emitted a USD that reopened from a separate
   directory with all 18 movable joints, five camera mounts and 52 mesh prims.
   Two upstream references to a material named `white` were unresolved.
   `nex212-aloha-asset.1bF9xy/alohamini2pro-usd.tar` on SeaweedFS contains
   the USD, license, converter log and inventory; its checksum passed.
   Camera calibration, live controls and task resets remain unverified.
   The upstream integration also ships a distinct parallel-gripper USD
   at `liyiteng/lerobot_alohamini@92b05d1a3978577fa87f84f6ed0f17beed8e4c8b`.
   All five USD layers matched their Git LFS identities. The asset opens
   with 20 movable joints, bounded mirrored clamps and authored drives.
   The private asset binding resolved all 20 joints and stepped for 24
   ticks in PhysX. The lift axis drifted 112 mm without a hold controller.
   In a separate zero-gravity probe, each 20 mm master-clamp command
   moved only its own pair. The follower mirrored the master within
   0.2 mm and both returned to zero. This verifies the authored coupling.
   Three virtual-base links report invalid inertia and unresolved visual
   references. `nex212-aloha-parallel.5DTqqd/native.tar` holds the checked USD
   and initial logs on SeaweedFS; subsequent controls are reported below.
- Actual native `Flux3Policy` and `Cosmos3EdgePolicy` class imports pass here.
  The pinned Edge LIBERO config declares two 256×256 cameras, 20 Hz,
  16-step chunks and ten action values (position, 6D rotation and gripper)
  under domain 5. This is not a six-channel SO-101 joint policy. Imports and
  config access do not qualify native processor execution or adaptation.
- A standard push `action_head.py` child run selected the regression
  checkpoint's encoder and state projection, strictly loaded 124 tensors
  and fitted a fresh flow head for one optimizer step
  (`8b12d684504248e08fc9494954fb6f8f`). Named resume reached step two
  (`3ae555dec4264581b2f201e66badfb9d`) with the selected tensors unchanged.
  The child receipt retained parent step four and digest
  `233df59e71f4c483a4881d038e00121612fbcade771bb65ab500a5bbdf0c823c`.
  The public fit test also rejects a changed input contract before mutation
  and resumes after the original parent is removed. Strict transfer records
  selected and retained tensors, parameter/buffer kind, trainability and
  identity-based ties by stage. It rejects ambiguous distinct tensors sharing
  storage before loading. Native optimizer/RNG equivalence remains open.

### SmolVLA normalization

The maintained push specialist fitted one step with physical joint ranges
(`a4f1a2db91d94f41b24481c2d7aed7bd`). A fresh fit using its saved statistics
(`38ff1bde726f4943b9c9443ff1c16b99`) matched every fitted tensor, recorded the
parent checkpoint digest and exported those exact transforms. The checkpoint
was rejected when read against a 30 Hz contract. The reloaded actor converted
injected −1 and +1 to the corresponding signed commands for all eight prompts,
with finite normalized state. Earlier selected-train-only specialist parity
covered push demonstrations whose jaw commands had zero variance. The logs,
checkpoints and actors are checksum-verified in SeaweedFS
`nex212-normalization.WQ6pqg`. These are normalization checks.

### Native vision features with a private head

The standard push action-head recipe accepts a local SmolVLA bundle instead
of ResNet weights. A regression fit completed two GPU optimizer steps
(`7be16b358a3f415184bb62ba58369b08`). Frozen vision and connector state
matched the native checkpoint exactly. For both real camera slots, pooled
features matched native preprocessing and `embed_image`; the unused third
camera remained masked in the native reference. The standalone export
matched the original actor's decoded actions exactly. This boundary uses
camera features only. The checksum-verified checkpoint, actor, and logs
are in `nex212-native-features.dPlaaE` on SeaweedFS.

### Manual phase receipts

- The LeRobot reader accepts `action_key=None`: it exposes camera windows
  and their temporal masks, with no labels. The test builds, finalizes and
  decodes a real action-free video fixture. The original action reader and
  imitation eligibility checks still use the existing paths.
- `push/visual.py` predicted the next wrist embedding without action targets;
  run `559639fecec0490aaa6d17567a2c0e68` reached step one. The tested recording
  was the same finalized push capture viewed without labels. The masking
  test sets invalid future targets to NaN and confirms zero gradient there.
- Run `2c84e31cd363404d9a75abcd50e0cfe9` transferred two wrist projection
  tensors unchanged while fitting a new action head. Run
  `60e24c3f408042488df37c409ddd3f2d` initialized from its action checkpoint,
  copied eight selected tensors, updated the wrist projection and exported
  a reloadable actor that emitted finite actions without future frames.
  All three phases started fresh and stopped at step one. These are execution
  receipts; mixed supervision, correction provenance and learned control
  remain open.

### Optional phase chaining

The private `so101/push/phases.py` runs those same three scenarios with
standard `train --scenario-file ... --run-dir ...`. All three reached one
GPU optimizer step. Each checkpoint's fitted tensors matched the manual
run bit-for-bit. MLflow runs: visual `d7b7fb10024540fe836e8ae63aeb9b9a`,
actions `d947bf5333f64c8b976578d6de913378`, refine
`cc0cd4851166421fbbcd3acaa09b6c4d`. Resuming the completed chain verified
its checkpoints and skipped all three. The CPU CLI tests exercised manual
parity, interrupted-child restart, missing checkpoint output and a
replaced parent rejected before downstream work. SeaweedFS archive
`nex212-linear.1PUffY/run.tar` retains the three checkpoints, final actor
and lineage; its checksum passed.

### Workstation storage

New runs write active checkpoints and MLflow to workstation-local storage.
Lance finalization and Isaac asset locks stay local as well; the episodic
acceptance ledger records failures for both operations directly on
SeaweedFS. Completed artifacts go to `/mnt/seaweedfs/NexuML/experiments`.
The archive `nex212-phase.MjYpi6` contains all three manual-phase checkpoints,
the final actor, logs and the head comparison. Its two artifact digests
verified on readback, and the final actor emitted a finite command after
staging from the archive to local storage.

The installed-wheel pooled SmolVLA retry completed 12 GPU optimizer steps
(`8d88b23b86e2489f9f1255aa2ecd0ffa`) with workstation-local inputs and
outputs. Its MLflow step metrics recorded all 24 selected windows:
8 region, 8 push and 4 per stack order. The original policy, trainer
checkpoint, fit log and MLflow database were archived at
`/mnt/seaweedfs/NexuML/experiments/nex212-pooled.18kZlw`; readback matched
the recorded digest. This supersedes the earlier interrupted installed
fit for execution evidence. Direct checkpoint comparison against the native
initial weights verified all 345 declared frozen tensors bit-for-bit,
122 changed trainable tensors (including action-expert attention and MLP
weights), and 33 other unchanged tensors. Every checkpoint tensor under the
native policy matched a source name. This does not establish learned control.

The installed actor finished 480 paced Viser ticks in three episodes.
Independent `evaluate --param tasks=all` scored **0/3 for every task**:
region `8a8fb5cc058f48df8fea8c98c721675d`, push
`743744b5aa504ea1bffcf6f00065c7ac`, red-on-blue
`697b635b81ca4fb68f7c8d0601ab2034`, and blue-on-red
`fcc0431ca3314ff3b16450a829e735ea`. Each finished MLflow run referred to
the same original package digest
`7245869bcded143309138e95294e4b093529223f88896f9cf0d9dfe3d4e02f9f`.
Increasing only `training.max_steps` from 12 to 13 did not advance training:
the existing epoch cap stopped the first continuation at step 12.
Extending both `training.max_steps=13` and `training.max_epochs=4` advanced
the same named run to step 13 (`8b9050c0506c4520b4c24c69b9863c75`) and produced
a separate package and standalone export. The original actor stayed intact.
`evaluation.tar` in the same SeaweedFS archive retains the paced playback
log and four independent episode reports; its digest verified on readback.
With seed 73, the resumed package and standalone checkpoint export emitted
exactly the same decoded actions for all eight prompts without importing
Isaac. SeaweedFS `continuation.tar` retains the step-13 checkpoint, standalone
package and parity receipt; its digest also verified on readback.

The installed push-only specialist (`b1e308464d3c4594970df7979b60fbb7`)
fitted two optimizer steps on four push windows. Its reloaded actor decoded
injected jaw commands −1 and +1 exactly for all eight prompts. On starts
166–168 it scored **0/3 per task** for canonical and separately for held-out
paraphrases. All reported initial states matched the installed pooled run.
`nex212-push-specialist-verified.3AL6NE` on SeaweedFS holds checkpoints and
the eight reports; both archives passed checksum verification.

The next installed-wheel push-only fit (`59ca1eb8523f47b8b08915bfc3176cd3`)
archived its state and action normalization tensors and resumed from step
two to step three (`5a96f5a24c5b4da496d5ae6b67fdb28d`). Standalone export
completed with the recorded dataset and both original pretrained weight
files absent from their configured locations. With the local model bundle
also removed, network connections and private-library/Isaac imports blocked,
fresh GPU inference matched the resumed package exactly on all eight
prompts under seed 73. The package and checkpoint were archived at
`nex212-portable-smolvla.H9bwp7`; the digest verified. Legacy checkpoints
with no archived stats still use the original restore path.

### Two-rate controller reference

The deterministic Arena bridge fixture feeds the existing compiled policy at
25 Hz and holds each decoded absolute reference for four 100 Hz controller
ticks. Horizon one replans on both reference ticks; horizon two consumes its
second buffered action on the next reference tick. The fixture rejects a
same-shaped incompatible mapping, rejects a reference whose observation is
40 ms old, and requires a fresh sample after clearing the policy and
controller together. Existing bridge tests cover selective reset and context
changes. The 25-test Arena bridge suite passed. These two-rate measurements
use a simulated clock; the paced playback and GPU replanning measurements
above are separate evidence.

### Franka lift

The private `franka/pick_lift/ppo.py` uses `IsaacContrib-Lift-Cube-Franka`
and the task's registered PhysX settings. The live binding checked the
seven Panda joint commands, signed binary gripper and 20 ms period. The
proprioception-only PPO smoke reached 80 optimizer steps and exported a
policy. Independent evaluation on the disjoint cube reset strip completed
five episodes and scored **0/5** (`c2855809b34f4975b02a3f59949b5de6`).
The lift package and report, the flow-matching report and head comparison
logs are in `nex212-heads-franka.eniQfV/run.tar` on SeaweedFS. Its
checksum verified.

The separate absolute-IK binding sends root-frame XYZ metres, an XYZW
quaternion and signed jaw. The first run's mapping ID mislabeled the
quaternion as WXYZ; Isaac Lab consumed XYZW and normalized it in the native
controller. On the disjoint strip at seed 17, the scripted
closed-jaw control passed in 149 ticks; the open-jaw control attempted the
same lift and failed after 199 ticks. Standard `collect` retained all three
training successes and both held-out episodes at 50 Hz (743 samples). It
starts each strip in a separate native process because Kit PhysX cannot
relaunch in the same process. The initial collection fault was traced to an
eager standalone USD import used only for a recorder type cast.

The private one-command regression head fitted two steps
(`1168a75e533b4ecd8cb3b619525c277a`), resumed to four
(`f511408aaa894c1c81fe14bff68b93a8`), exported separately and scored **0/5**
(`c240a18a0a064519a610b029162220fa`). The maintained package from a fresh
two-step fit (`fc6db421eabb489b892328757bbd632d`) completed one full paced
Viser episode (250 ticks) and scored **0/5** through its installed handoff
(`3d1c698eb47e40eea0fd2419462df618`). SeaweedFS
`nex212-franka-ik.VcwiwV/run.tar` retains the raw and finalized recordings,
checkpoints, policies, matched controls and reports with a verified digest.
Franka placement, push, stacking and learned lift remain open.

After correcting the mapping ID, standard collection retained 3/3 training
and 2/2 held-out lifts again. Fit `ee5736761a8d44a8ab6a3bba380ead82`
resumed from two to four steps (`b5822164c8514022b358cfecfc8b5d4b`).
The standalone actor ran one 250-tick paced Viser episode and scored **0/5**
independently (`cddba54871c44466b8b987c6e8ad01b2`). The original installed
handoff still scored **0/5** on the old package
(`5366a852167849b8a0771c2568d0aed3`). The corrected workflow rejects the
same-width joint action and the old mapping for new fits. New capture, fit,
export and reports verified in `nex212-franka-xyzw.RwXgVB/run.tar` on SeaweedFS.
For seed 9000, the exported actor's first quaternion matched the live
controller's desired unit quaternion after normalization, component for
component in XYZW order. `nex212-franka-native-rotation.OqBSw2` retains this
probe and log.

### Independent review

The corrected Franka rotation mapping also passed a focused independent
review of saved factory and handoff compatibility.

The public, private and tutorial diffs were independently reviewed at the
development revisions, with a second pass on the recorder/split guard and
Franka integration. Review found a missing native split contiguity guard;
the writer now rejects an unrepresentable range, and standard and Lance
exports were tested with interleaved original episode IDs. The SO-101
tutorial now scores the chosen resumed package explicitly, and the public
CartPole example passes its run directory as a scenario argument instead
of rewriting the file. The G1 tutorial already explicitly installed the
private checkout; no setup change was needed for that finding.

The same SeaweedFS volume is visible on ika at `/mnt/persistent`. The
workstation `NexuML/experiments` directory was read-only for the Isaac pod
identity; the pre-existing `/mnt/persistent/nexuml/isaac-workstation`
directory is writable there. No shared mount or permission settings changed.

### AlohaMini stand under gravity

The private parallel-gripper USD now has separate simulation drives for
base, lift, left arm, right arm and the two jaw masters. The slave jaws
remain native mimics. At 120 Hz in a bare scene, the lift settled 0.49 mm
from its reference and the maximum arm hold error was 0.0083 rad. Each side
tracked a 0.12 rad shoulder pulse within 0.000002 rad and a 20 mm jaw-master
pulse within 0.81 mm; mirror error was under 0.001 mm. The opposite arm
changed by at most 0.00003 rad, and resetting reproduced the baseline
hold. The logs and probe are checksum-verified on SeaweedFS at
`nex212-aloha-stand.qFflMN`. The upstream virtual-base inertia and missing
placeholder visual warnings are still present.

All five camera mounts matched the supplied translation and orientation,
the native parent-link transform, and 640×480 intrinsics (fx=fy=320).
All produced nonconstant RGB with targets in the calibration scene. The
front and back mounts on the base required a 120 mm near plane to see
past the body mesh; it is recorded in the simulation binding. The views
are configured at 30 Hz; task workspace visibility and timestamp alignment
are still open. See `nex212-aloha-camera-bindings.W61520` on SeaweedFS.
Reaching, object contact and the manipulation suite remain unverified.

### Mixed supervision batch validation

The ordinary tensor loader rejects batches mixing absent and present target
schemas, independent of row order, instead of silently discarding later
labels. Matching target schemas retain explicit validity masks and valid zero
actions. The 82-test collation, LeRobot ingestion and phase selection passed.
A private joint-objective test verifies that the weighted training loss and
gradients use only valid video and action rows, including a valid zero
action. Combined fits with actual corrected recordings remain open.

### Same-phase continuation comparison

The CPU push flow-matching recipe ran to step four both uninterrupted and
after a two-step checkpoint and `train --resume`, with the same recordings,
encoder weights, seed and effective settings. Six trainable head and state
projection tensors differed; the largest absolute difference was 0.000329465.
The checkpoint restores optimizer and loop counters, but the normal
DataLoader has no checkpointed sampling cursor, and training RNG is not
restored. This does not meet exact continuation. Logs verified in
`nex212-resume-parity.YC2c1W` on SeaweedFS.

After the camera and batch validation changes, all four local wheels built
and installed in an isolated target. Public imports loaded neither Isaac
nor the private package. Thirty-three targeted installed tests passed.

### Upstream scope split and exact continuation

NexuML fast-forwarded from `80964331` to `8af31d79`, retaining all earlier
code and receipts. NexuLibrary was already at its remote head `104a1d23`.
The tutorial fast-forwarded from `51fefcb4` to `a2751c84`; the local
README edit was reapplied and verified, and its VS Code, devcontainer and
test edits remained in place. There were no divergent local commits.
[Expansion](../../expand-robotics-models-and-embodiments/tasks.md) retains
the deferred qualification work.

On the split baseline, ordinary CPU push `action_head.py` with
`method=flow_matching` reproduced the 4 versus 2+2 mismatch: six tensors
differed by up to `0.0003294646739959717`. With
`-O training.deterministic=true`, both schedules reached bitwise-equal
tensors after the fix. At batch size 32, a second CLI comparison ran 5
steps versus a fresh-process `train --resume` from step 2 with the same
two-epoch cap. Both checkpoints reached epoch index 1, two batches into
its three-batch epoch. All five MLflow action losses, model and optimizer
state, scheduler state, and final Python, NumPy and CPU Torch RNG matched
exactly. The resumed run preserved the original export byte for byte.
`nex212-resume-exact.WldmpX/comparison.tar` on SeaweedFS holds the
checkpoint, policies, logs and proof; readback verified its checksum.

The existing trainer checkpoint saves the consumed native Torch batch
cursor and uses the existing seeded loader to reconstruct the stream.
Tests compare batches, stochastic inputs, losses, registered model
buffers and optimizer and scheduler state for mid-epoch and epoch-boundary
checkpoints, including two prefetched workers. The check applies to seeded,
single-process deterministic fits over unchanged, replayable map-style
data without persistent workers. GPU RNG is stored on the training device;
the exact comparison was on CPU. Other loaders, unseeded or distributed
runs, external mutable state, and older checkpoints do not have this
bitwise guarantee. Parent weight selection still starts fresh optimization.

### SO-101 catalog, inputs and mixed fit

NexuLibrary `59eef77` shares tray and region recipe code while preserving their
distinct physical tasks. Trusted installed handoffs select the matching
separated stack order, continuous sequence or region/tray scorer. The old
privileged stack actor keeps its explicit asymmetric evaluator. Sixty
resolved explicit evaluator payloads matched the pre-migration versions.
The catalog regression selection passed 180 tests (19 optional skips),
including the push dwell/no-lift, sequence and historical binding checks.

The private heads and phase recipes use the ordinary local encoder cache or
an explicit `encoder_weights` file. A clean cache rejected the fit before
training; `--fetch-missing` fetched the upstream ResNet-18 file with digest
`f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec`
and completed one CPU optimizer step. Existing SmolVLA setup verifies pinned
model and processor assets; collection preflights its codec before opening
the simulator. Offline fitting continues to use recorded inputs only.

SmolVLA now validates ordered front/wrist bindings and compatible six-channel
projection and normalization shapes before building an actor. SO-101 tests
exercise the telemetry projection, normalized-to-executable action mapping,
and both jaw signs. Deterministic fixtures reject incorrect arm and camera
identity, delta/absolute mode, Cartesian frame and rotation convention,
gripper mapping and control period. The targeted physical selection passed
134 tests (11 optional skips); this does not qualify another robot.

`so101/pick_lift_spaced/mixed_supervision.py` fitted current/future wrist
pairs, demonstration actions and executed teacher suffixes with separate
masks and three declared loss weights. The real CPU input contained 1,351
video pairs, 166 demonstration targets, and 1,516 correction rows from
61 validated takeover suffixes. The suffix commands matched executed teacher
actions after takeover, and train/test and source identities were disjoint.
An explicit parent checkpoint matched 126 selected tensors and started a
fresh optimizer. The named fit and continuation reached steps 2 and 4
(`1ebb190ea2f34ef0b02254956168b556` and
`f19ff0792cb04721a63551cfdb717264`); the first export remained unchanged.
Standalone policy inputs exclude future frames and targets. Independent
scoring of the step-4 export reported **0/3** (`922b3c1bdea340d9bb86f15db2fa0c2f`),
separate from the deliberately unlabelled held-out data view. SeaweedFS
`nex212-mixed-tracked.ine9Or` retains input digests, fit/resume logs and
the verified policy/checkpoint/report archive.

An uninterrupted four-step run from the installed wheels matched the tracked
two-plus-two mixed fit exactly: model and optimizer tensors, scheduler state,
fit RNG, consumed batch cursor, and all four weighted training losses.
The demonstration term was absent for the middle two batches. Lightning
carried a stale action-only metric from the earlier labeled batch; the
uninterrupted log has one extra stale entry at the restart boundary.
This did not contribute to the weighted loss. The uninterrupted checkpoint,
tracking database and comparison are in checksum-verified SeaweedFS archive
`nex212-mixed-exact.MYFY8F`.

### Clean-wheel workstation replay

The four installed wheels were built from clean archives of NexuML
`526e4daf708850cc7b9426a1cafadb0e49651c4a`, NexuLibrary
`59eef779db4e1bf41371511705f42c2b99a7006b`, and NexuMLTutorial
`733791672b351c13b1f7c31a752c5429c10e594c`. They ran against the existing
Python 3.12 robotics dependencies. Public imports still work with Isaac and
NexuLibrary imports blocked. The tutorial suite passed 31; installed selections
passed 51 (catalog, contracts and mixed supervision), 75 (Arena, historical
provenance, offline trainer and MuJoCo humanoid) and 12 (Franka and G1, three
optional skips). The public continuation, datasets, export, reinforcement and
phase selection passed 169 with two optional skips.

The installed `nexuml` entry point ran the documented recipes from the clean
snapshots. The package console script was invoked through the selected Python
because the verification scratch mount disallows direct execution.

| Recipe | Fit | Independent development score | Package SHA-256 |
|---|---|---|---|
| SO-101 joint PPO | 80 → 160 updates | 0/3 | `474a7d1341d4b340caa23d64311dde1d68f0da9ef76acc971f86e8855d2fd4fa` |
| SO-101 joint SAC | 96 updates | 0/3 | `82beb1353ac493724ac5aa5c0b218847edc598be1b8e134e41137725296d733e` |
| SO-101 joint TD3 | 48 updates | 0/3 | `d146bf2297eeb9cf717702dd47c9d8ab846028a1a7c0365fbc0f2b260038df97` |
| SO-101 separated-lift ACT | 8 → 16 updates | 0/3 | `b7a80a338d939a2486042249bc7d3d4ee6ffd26e82fe93c6ddf1d4be88c2` |
| SO-101 separated-lift Diffusion | 2 updates | 0/3 | `75cf3e3e2df309397ab569b3d13e64b03ec50ab22447a19154637d0214145e23` |

All five fits used CUDA. The scores used the first packages and starts
166–168. The capture retained 3 train and 2 held-out lifts; ACT and Diffusion
fit on that fresh dataset without opening a training simulator. PPO and ACT
each completed 360 paced Viser transitions in three episodes. Joint PPO needed
the documented `--device cuda:0` because its older handoff does not select a
GPU. ACT's named continuation and standalone export both produced separate
packages. The standalone actor also scored **0/3**
(`0cb6e3454d9840ca841cb5ccc7258cfa`). All independent MLflow evaluation
records finished, with separate episode reports. The loopback MLflow UI
started against a copy of the ACT run database on the worker. Commands,
outputs, dataset, wheel digests and tracking databases are in checksum-verified
SeaweedFS archive `nex212-clean-workstation.qYAVBr`.

The installed joint-reach evaluator in NexuLibrary `9929346` keeps continuous
playback and fixed Arena scoring in one trusted handoff. A fresh export then
played 360 ticks and scored **0/3** through plain `play` and `evaluate`,
with no handoff overrides (`c4b8a8e3a5244c548263f00e0ade36dc`). The older
exports still work with the tutorial's explicit CUDA flag. Both commands
and their outputs are in `nex212-reach-handoff.s000LN` on SeaweedFS. A repeat
using the final private wheel completed all 360 playback transitions via the
same default. That wheel passed the full private suite: 429 tests, 29 skips.

The three installed private push heads each completed one CPU step and
exported anew (`nex212-clean-heads.pTB1Jj`); the earlier 0/3 scores for each
head are the separate development comparison above. On the same installed
packages, the manual and chained recipes each ran one step per phase. Their
124 visual, 130 action and 130 refinement tensors matched exactly. Named
resume of the completed chain skipped all three phases. See checksum-verified
`nex212-installed-phases.BvWZM4`. The guides use these standard entry points;
all 57 local links and every Bash block checked out. The shared resume example
now extends both budgets for recorded fits.

The independent reviewer inspected the complete committed public continuation,
private stabilization and tutorial deltas without finding a material defect.
Follow-up type narrowing for the two installed camera scorers eliminated the
four new private diagnostics; the same scoped comparison still reports 53
diagnostics already present on `104a1d23`. The focused catalog and Arena rerun
passed 32 tests. The full installed robotics suite exposed a placement alias
that resolved its evaluator in another checkout. The normal scenario loader
now resolves the shared evaluator relative to the selected recipe in
NexuLibrary `95c0247b336d38b2a278904fa64d90b820377981`. The full rerun passed
429 tests with 29 skips. Current-code reload parity covers retained PPO/SAC/TD3,
ACT/Diffusion, pooled SmolVLA and G1 packages. Camera slot bindings are checked
when building a SmolVLA actor; a trusted explicit evaluator is responsible
for its legacy camera paths when the serialized observation contract does not
identify their physical sources.

The tutorial CUDA playback correction is `077e167`. The tutorial worktree
later fast-forwarded to upstream `180388d`, which adds separate NEX-255 SITE
documentation. The local README, VS Code, devcontainer and test work stayed
in place.

### Fresh locked SmolVLA workstation replay

The existing ika GPU pod installed the checked-in Physical AI group from
`uv.lock` into a fresh environment, then loaded all four clean-built wheels
from an isolated target. The test staged the compatible SO-101 dataset and
local model bundle to worker-local disk, leaving the shared pod environment
unchanged. The vendor image disabled managed Python downloads by default;
enabling them for the temporary install gave the documented setup a clean
Python 3.12 interpreter.

The pooled recipe completed 12 GPU optimizer steps
(`d777eeb2aae8406abdaea63901496399`), observed the intended 8/8/4/4 windows
and resumed by run directory to step 13 (`2d7e834182744018a2b1999723e60f39`).
The original package independently scored **0/3 per task** on 166–168:
region `2c132a30c43949919bbb0a85d84b37e6`, push
`a7805b64d3bb49baa2183ac76b02b9c2`, red-on-blue
`724b15b866af44baa5bced061a5660f0`, and blue-on-red
`117ffb39e67345fda889d1fdd8f0ef61`. All four reports matched the original
package digest. The commands, lock and wheel digests, fit/resume history
and score reports are in checksum-verified `pooled.tar` at
`/mnt/persistent/nexuml/isaac-workstation/nex212-locked-smolvla.sNWhh0`
on the ika SeaweedFS mount.

The installed push specialist fitted two GPU updates on four push windows
(`c4c84ec2c31b473a872cf9ebd531d532`) and scored **0/3 per task** on the
same four suites. Its exported digest is
`572cdfb980adc94c2c2fed56a57680b3dbbe2256ff6c74015989899cb4637955`.
The local Kubernetes exec session timed out before the four-task score
finished, but the evaluator kept running in the pod. All four reports
eventually finished on the same starts and referenced that export; the
checksum-verified `specialist.tar` in the same archive preserves the logs
and reports.

The locked pooled actor completed 480 paced Viser transitions in three
episodes. Standard `export --checkpoint` wrote a standalone actor from
step 13; both named packages retained their recorded digests. The original
package digest is `9f213200fa884adaccfc7ac6a8279db3c692d88d3c6b0e1e89ae8594342b78d6`;
the standalone digest is `822cef415381a59f7cd82a79535956a17632041af8b9c907fedc1a42d7a019d8`.
Commands, logs and the standalone export are in checksum-verified
`play-export.tar` in the same archive.

The public [source CI run](https://github.com/NexuFed/NexuML/actions/runs/50682977993)
passed static checks, documentation checks, simulator checks, the Isaac Lab
job and the Python 3.12–3.14 test matrix. Distribution builds, validation
and wheel rebuilds passed. A newer evidence-only push superseded that run
during the first installed wheel smoke, so the aggregate was cancelled.
On the pushed evidence revision `25657a31`,
[CI](https://github.com/NexuFed/NexuML/actions/runs/50690598164) passed the
Python 3.12–3.14 matrix, simulator tests, static checks, documentation and
Studio checks, and all public wheel smoke tests, including the rebuilt
wheels. The first Isaac Lab attempt reached its 40-minute timeout during
dependency installation. The
[targeted retry](https://github.com/NexuFed/NexuML/actions/runs/50690598164/job/156454237632)
passed the native GPU smoke, and the aggregate CI check finished green
on attempt 2. The exact native PhysX CartPole transition test also passed
in the fresh locked ika environment. Its first pod invocation inherited
the vendor image's `PYTHONPATH` and imported the image's old public
library; clearing that inherited search path let the locked interpreter
run the selected checkout. Both logs and checksums are in the locked
SmolVLA archive above.
The revisions differ only in these OpenSpec receipts. The private
compatibility workflow does not trigger on this branch without a pull
request, and the tutorial branch has no workflow. Their installed checks
and known static baselines are recorded above.

`openspec validate refactor-composable-robotics-scenarios --strict` and
`openspec validate expand-robotics-models-and-embodiments --strict` both
passed. The refactor is at 34/35 and the expansion remains at 0/14.
`uv lock --check` passed, and the expansion and episodic change files match
the upstream split commit.

### NEX-255 branch compatibility

Read-only three-way comparison with NexuML `dba53a7b` and NexuLibrary
`94fe31dc` found a textual overlap in `torch_backend.py`, plus the private
multitask recipe, recorder, manipulation evaluator and SmolVLA model/policy.
During future integration, keep the NEX-212 deterministic batch cursor and
the NEX-255 explicit training-generator path in their respective loader
modes, with only one owner of continuation state per run. Preserve the
ordinary named-run and checkpoint export paths alongside NEX-255's bounded
episode checkpoints. On the private side, carry forward the installed
evaluators and SmolVLA camera/width validation alongside the recorder and
approved offline normalization changes. Saved factory names and the historical
sampling preset are compatibility inputs. No combined branch was built;
neither NEX-255 worktree nor branch was modified.

The parallel integration branches subsequently incorporated the NEX-212
code. Their current local heads, NexuML `9ca1755e` and NexuLibrary
`aa5eacbf`, contain `25657a31` and `9929346`, respectively. The earlier
textual overlaps were reconciled there in `7a6533ca` and `c3285d7`.
This ancestry check does not verify the combined behavior.

The [episodic merge hold](../2026-12-22-add-episodic-physical-ai-learning-workflows/acceptance.md)
still applies. A laptop operator must verify private Viser and MLflow access,
including reconnect and port reuse. A second operator must follow the joint
reach and camera ACT lift guides unaided and record the selected packages and
matching independent scores. The worker-side smoke and diff review do not
close either check. Earlier D9 evidence, teacher floors and perturbation
protocols remain intact; no bounded run above is a new D9 result.
