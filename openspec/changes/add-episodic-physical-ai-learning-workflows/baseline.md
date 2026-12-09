# Episodic learning baseline

## Current execution decision — unified runtime and WAM recovery (2026-12-04)

The user now directs one uv-managed environment for Isaac Sim/Lab/Arena, TorchRL, LeRobot/Lance, ACT, SmolVLA, LeWAM and Cosmo Small WAM. Historical split-profile lock and WAM deferral below describe prior experiments, not the current strategy. The user authorizes investigating a consumer override of Isaac Sim's filelock==3.25.2 in favor of LeRobot's compatible range, with real native and contention/cache validation. Exact package resolutions belong in uv.lock, not project metadata; keep only justified bounds. No separate offline/Isaac/model runtimes, even for incompatible foundation models. A disposable validation copy of the same candidate environment is allowed. Defer additional GR00T and SONIC work; retain prior N1.7/controller evidence and use existing Apple-to-Plate AGILE reference for lightweight WAM feasibility. This direction supersedes earlier recommendations to split runtimes or defer all WAM work. It does NOT establish any new runtime, calibrated model, training or closed-loop proof.

See design.md D0/D3a/D3b and tasks.md §0/§3/§4/§5.8. LeWAM's import fix, native tests and manual train-only calibration are historical probe evidence only; solve video-backed calibration and full policy round-trip. Cosmo is an additional required pretrained SO-101 WAM candidate (https://github.com/Mandred009/Cosmo_Small_WAM), not NVIDIA Cosmos Transfer. Its source currently declares LeRobot 0.7.0 and NumPy <2.3; validate common versions, native checkpoint initialization, relative targets, temporal masks and actual Arena execution. No new package, model or simulator runs were executed by this amendment.

## Shared-runtime qualification — 2026-12-04

NexuML `446bbf52` removed exact manifest pins. The first disposable
checks below preceded the unified 448-package lock and its subsequent
working-prefix and stock-Ray installs. Current run receipts are in
`/tmp/opencode/nexuml-unified-physical-ai.TqNb3Q/full/`.

- **Kit plus offline fitting.** A copy of the existing Python 3.12.16 environment
  was synced with a disposable lock (`0a621a6e4bdd78dfb4a3931da10f1083a4af03120c848828bf5673314161bcb4`,
  SHA-256). On an RTX 4080 SUPER, one interpreter used Lab 3.0.0, Sim 6.2.0.0,
  LeRobot 0.7.0, Filelock 4.3.2, NumPy 2.2.6, OpenCV
  `opencv-python-headless-noffmpeg` 4.14.0.94rc3, Torch 2.11.0+cu130,
  TorchRL 0.14.0, TorchCodec 0.11.1+cu130 and Transformers 5.22.2.
  Filelock reentry, cross-process exclusion while held, release and local model
  cache lookup passed. The CartPole test kept the public tutorial's capture,
  conversion and regression learner, with an explicit Kit PhysX/RTX camera
  configuration. It recorded six reset episodes, converted to both formats,
  completed 16 optimizer steps offline (held-out MSE `0.1374443918466568`)
  and scored the reloaded package at `0.11509689223021269` mean return on
  two fresh Kit episodes. Both Kit runs cleared the simulation context.
  The Kit processes used the vendor environment shim and vendor USD libraries
  before the workspace USD distribution; an unqualified launch failed on USD
  symbol resolution. Offline processes needed neither launcher setting.
- **Packaging and upstream bounds.** The candidate replaced Sim Core's
  `filelock==3.25.2` with `>=4.2.1,<5` for LeRobot; Sim Kernel's NumPy 2.3.1
  and Click 8.3.3 pins with `>=2.2,<2.3` and `>=8.4.2,<9` for the WAM
  stack and LeRobot's Hub client; and Lab's Transformers 5.10.4 with
  `>=5.22,<5.23` for SmolVLA. The Arena-oriented candidate also tested
  `websockets>=16.1.1,<17` against Kernel's `>=12,<15`. These are scoped
  experiments; remove each override when upstream permits the shared range.
  The dependency check reports those metadata mismatches, the existing
  security overrides (Kernel `urllib3==2.7.0`, `requests==2.32.3`), and the
  LeRobot OpenCV distribution substitution. No clean dependency-check claim.
  The pip Sim probe reused a cached `idna-ssl` wheel only in the disposable
  lock. The ordinary pip Sim binary plan still rejects the source-only
  `idna-ssl==1.1.0` edge; the vendor Kit base supplies it.
- **SmolVLA dependencies.** Upstream `num2words==0.5.14` depends on `docopt`.
  Two local builds of the unmodified `docopt==0.6.2` sdist
  (`49b3a825280bd66b3aa83585ef59c4a8c82f2c8a522dbe754a8bc8d08c85c491`)
  with uv 0.13.5, Python 3.12.16, hash-checked Setuptools 81.0.0 and
  `SOURCE_DATE_EPOCH=1400000000` produced the same pure-Python wheel
  (`2a671cc3dd7eacb088b2c059463fb9e948987b9f21faa4324a82746bca6abef6`).
  In a disposable sync, `num2words`, the parser, SmolVLA policy and native
  processor factory imported and ran the parser checks without importing
  Isaac. The resulting lock (`9b03e66ca277dbe9810309a7dcf0b44cadfca1bd5e3cc12a7f550535cf9083e8`)
  also used WebSockets 16.1.1. The Kit capture, conversion, 16-step offline
  fit, reload and independent two-episode evaluation reproduced the same
  results. The LeRobot data and packaging checks passed (103 tests).
  No pretrained weights were fetched or fitted. The ordinary upstream
  install is still blocked by wheel availability; the
  [argparse change](https://github.com/savoirfairelinux/num2words/pull/623)
  remains open. `lerobot/smolvla_base` at
  `5e8d12a6e2975b0e5e5fce7c8caf47c371d257b6` (Apache-2.0) lists a
  906,712,520-byte checkpoint. Its configuration uses native
  `load_vlm_weights=true` and three camera inputs; its processor uses
  `HuggingFaceTB/SmolVLM2-500M-Video-Instruct`
  (`4cde9d208e19519c36917aa170fffc7e381aa0ad`, Apache-2.0,
  2,029,990,624-byte weights). Map the two simulated cameras and qualify
  the native missing-view path before finetuning.
- **Arena.** The official `main` resolved to `a9ecd4a49ac09e4562490e86cbcf1b05ac180e2b`
  in the probe. WebSockets 16.1.1 has upstream wheels; the issue is the Sim
  Kernel upper bound. With scoped overrides the pip Sim graph resolved 448
  packages. Both the pip and vendor Kit binary plans stop at the official
  Arena Git package, and the graph also has wheel gaps for cuRobo v2
  (`78fd485fa82d9b9a063fb4985e371814587e666a`), `moviepy==1.0.3`,
  `nflows==0.14` (sensitivity analysis) and `imgui==2.0.0` (teleop UI,
  no Linux x86-64 CPython 3.12 wheel).
  After the user approved these scoped builds, `uv sync --locked` installed
  the original upstream distributions in the disposable copy without local
  wheel sources. Allowlisted registry builds were `idna-ssl`, `docopt`,
  MoviePy 1.x, `nflows` and `imgui`; all other locked registry distributions
  were wheel-only. Arena and cuRobo used their official Git sources.
  The candidate lock SHA-256 is
  `f5fe3efa3348abed9fe2c47fa443e110299d8068a0dd78bef951fd85ec2b7a51`.
  This candidate again passed Filelock/cache checks, six native Kit camera
  episodes, both exports, 16 offline updates and the two-episode reload score.
  Arena, cuRobo and SmolVLA imported without starting Kit, and 103 data
  and packaging tests passed. The same lock was submitted to one stock Ray
  GPU worker as `raysubmit_r77VUdHzbpUKtPme`; that request did not schedule
  within 900 seconds. The one-CPU retry `raysubmit_1NryU51VSfkY9NbV` uses
  the earlier working placement request. LeWAM still needs an installable
  source revision for the reviewed port, and Cosmo needs native package
  qualification.

- **Workspace Physical AI group.** The generated `uv.lock` SHA-256 is
  `f732c963e46d49b4e8ac02a9f554e7f1a33462d827d2918c488ca594a654ea00`.
  Its 448 package identities match the full candidate. The `physical-ai` group
  replaces the Isaac/LeRobot conflicts; `python3 scripts/sync_physical_ai.py
  "$PWD/.venv"` performs one scoped locked sync. The same command succeeded in
  a disposable prefix and then in the working `.venv`. The disposable run
  verified Filelock/cache access, six native Kit camera episodes, both exports,
  16 offline updates and a clean two-episode native reload (mean return
  `0.11509689223021269`). The working interpreter passed 219 data, package,
  Arena adapter and sensor-history tests (four skipped).
  `uv pip check` checked 401 installed distributions and reported 12 metadata
  discrepancies: Lab Transformers; Sim Filelock, NumPy, Click, WebSockets,
  urllib3 and Requests; cmeel-boost NumPy; three packaging declarations
  (OvPhysX, vcs-versioning and virtualenv); and the substituted LeRobot
  OpenCV provider. The install guide records the original constraints and
  when to remove the overrides. Ray retry `raysubmit_1NryU51VSfkY9NbV`
  reached a stock worker but failed while cloning Arena's upstream
  `submodules/Isaac-GR00T`. Canonical job `raysubmit_TAJwNXQ19pqFGKf9`
  retried with that upstream GitHub SSH URL mapped to public HTTPS. The
  stock GPU worker built Arena, cuRobo and `imgui` and installed 401
  distributions with the lock SHA-256 above. The job succeeded: six native
  camera episodes, both exports, 16 offline CUDA optimizer steps (test
  action MSE `0.1297103315591812`) and a separate native process that
  loaded the package for two episodes (mean return `0.11518600629642606`).
   This qualifies the CartPole workflow on the shared lock. It does not
   establish remote SO-101 model updates, Lance camera reads for those
   models, or remote manipulation benchmarking. The locked Lance reader
   and its current upstream main still load TorchCodec for RGB. The
   working local loader has shared FFmpeg and NPP 13; the stock worker
   previously failed on both. A PyAV standard export is a working
   alternative, but does not qualify Lance RGB.
   The LeWAM upstream still exposes only its unchanged `main`; the pinned
   Cosmo `main` and its `exp` and `pre-cleanup` refs have no build manifest.
   The reviewed model patches run in the locked interpreter from pinned
   source checkouts. A fetchable revision for each patched package is
   still needed to install both through the canonical lock on local and
   remote workers.
- **SO-101 ACT and LeWAM.** The disposable Lab/LeRobot candidate completed
  a 13-step CUDA ACT fit from NexuLibrary `2933fd2` using its native scenario,
  with held-out loss `0.8060351014137268`, a trainer checkpoint and an
  exported policy. In the full candidate the interrupted two-epoch
  NexuSession fit resumed from step 13 to step 26, changed the action head
  after each epoch, and gave the same native loss after changing padded
  action labels. NexuLibrary `2668573` uses the existing 20 Hz task's
  Newton physics, front/wrist cameras, joint-limit arm and binary gripper
  under Arena's maintained runner and episode recorder. The six-demonstration
  ACT package ran all 50 held-out seeds 10000–10049: 0/50 placements and
  mean episode length 120. A separate scripted positive control on seed
  166 reached native placement after 116 steps. No benchmark data was read
  or generated for training by this evaluation. The Arena/placement tests
  passed (24 passed, three simulator tests skipped in the hermetic run).
  Wrist-only ACT (`f08364b`) took 174 updates, held-out loss 0.74147,
  and scored 0/50 on the same starts. Its observations were wrist RGB and
  joint positions; the control and success contracts were unchanged.
  The [LeWAM port](patches/lewam-lerobot-0.7.patch) applies
  with `git apply` to upstream `5639900ea73b9fd4c684eb7dd84c9af23bf3be5d`.
  It fixes the processor import, moves WAM autocast precision to
  `autocast_dtype` (LeRobot 0.7 owns parameter `dtype`), and lets the native
  calibration use decoded local videos and explicit training episode IDs.
  A supplied base-frame reader uses the same path for Lance. Old LeWAM
  recipes that set the string autocast `dtype` must use `autocast_dtype`
  with this port.
  All 85 upstream tests passed (`MUJOCO_GL=egl`) in the Kit-capable
  disposable interpreter. A native VAE update changed its posterior weights.
  The subsequent six-episode calibration visited 693 frames (front and
  wrist: 1,386 images; 12,474 latent values per channel). Train IDs were
  0–5; episode 6 was excluded. Standard LeRobot/PyAV, the existing Lance
  reader and a temporary lossless image-backed fixture made from the same
  decoded frames produced identical frame-sequence digests
  (`9ddb3081fcda33a8790f79a0007fa9f10d8be52b2a92ef030e2267a32ee1c493`).
  Means and sample standard deviations matched at absolute tolerance `1e-6`;
  calibrated checkpoints strictly reloaded, including processor files.
  Reloading the Lance calibration for native world training, four CUDA updates
  changed both denoiser heads while the frozen VAE and its buffers stayed
  bitwise unchanged. On held-out windows, including terminal padding, action
  and world losses were `0.898860` and `0.806366`. Changing the conditioned
  actions with the sampling seed fixed shifted predicted frames by mean
  absolute `1.27e-6`. This establishes action dependence for the tiny probe,
  with no comparison against actual counterfactual outcomes.
  NexuLibrary `96cf736` and `e068852` ran the VAE and the masked world/action
  phase through NexuSession. Both resumed from step 87 to 174 without
  importing Isaac. The world phase changed both heads and EMA, with the
  calibrated VAE and its buffers unchanged. NexuLibrary `6f2fff3` exports
  the native EMA sampler, VAE, statistics and caller-owned history/chunk state.
  The [packaging patch](patches/lewam-python-package.patch) keeps annotations
  on native dataclasses concrete for clean package loading. All 85 upstream
   tests also passed with this second patch. The packaged modules suppress
   registry side effects inside an archive; the native package still registers
   its config and processor. The joint and action-only archives each loaded
   twice in one clean interpreter and produced identical seeded commands
   without the native training source. On CUDA, the clean-process
  package matched the ten-tick, two-stream reference within `3.4e-6` commands
  and independently reset one stream. In the working environment, Arena
  scored the joint LeWAM package on seeds 10000–10049: 0/50 placements and
  mean episode length 120. It needed neither the patched source path nor
  the training data. The matched action-only ablation used the same calibrated
  VAE, six training episodes and 174 optimizer steps. It scored 0/50 with
  mean episode length 120 on the same starts. Its held-out action-only loss
  was 0.56571; this excludes the world objective.
  On separate held-out seed 9104, native `reset_to` restored the same state at
  tick 40 for recorded lift, release and lateral-nudge command sequences.
  After eight controls the red cube reached heights 0.0920, 0.0193 and
  0.0192 m respectively. Compared with actual front/wrist images at offsets
  7 and 8, conditioned pixel MAE ranged 0.2639–0.3663, versus 0.0094–0.0303
  for copy-last and 0.3269–0.3468 when marginalizing actions. Reversing the
  action order changed the measured MAE by at most `3e-8`. This one restored
  state did not establish useful physical forecasting. Training source
  still needs a locked revision and fuller counterfactual coverage.
  At a second restored start (same seed, tick 36), the three branches
  reproduced distinct lift/release outcomes (final heights 0.0680,
  0.0208 and 0.0206 m). Conditioned pixel MAE at offsets 7/8 was
  0.2666–0.3705 versus 0.0104–0.0250 for copy-last; reversal changed
  MAE by at most `6e-8`.
  NexuLibrary `412cd54` saves Torch CPU/CUDA RNG in the trainer checkpoint:
  the next 12 draws on both devices matched exactly after reload and the
  run continued from 4 to 8 updates. Uninterrupted versus resumed weights
  were not bitwise identical.
- **SmolVLA.** The approved pinned base and backbone safetensors matched
  their Hub digests. Native LeRobot 0.7 strictly loaded both checkpoints.
  Front/wrist images mapped to two pretrained camera slots, the third slot
  was masked by the native processor, and the final example had one valid
  action of 50. Changing the instruction changed the fixed-noise objective.
  In a two-update native probe, the prediction head changed, the sampled
  frozen vision weights did not, and fixed-noise held-out loss changed from
  0.20400 to 0.50605. Peak allocated CUDA memory was 1,916,142,592 bytes.
  NexuLibrary `4fdd5d7` trained with NexuSession and resumed 2 to 4
  optimizer updates. The single-instruction policy loaded in a fresh
  process and reproduced its seeded 50-control chunk and selective reset.
  It scored 0/50 placements (mean episode length 120) in the independent
   Arena suite, without pretrained-source paths or training data. The
   unadapted base on the same instruction, train-only normalizers and
   50 starts also scored 0/50 with mean length 120. Package SHA-256:
   adapted `07dfcb390a1c19fcd1a4ad6724f7efb7b858770a2fb96e84a54ed5cdc33a9b52`;
   unadapted `75335a8f52f6d6f116669aa9bd64cfa06e63c76c6ca41f32d68622ffc4df766e`.
   NexuLibrary `07a00c2` collects both cube orders and trains one policy
   on the recorded instructions. Standard LeRobot and Lance agree on task
   metadata and split membership: ten training episodes and three held-out
   episodes with disjoint reset groups. The offline fit resumed from 87 to
   174 updates, changing the action projection in both stages, and had
   held-out loss `0.60544`. For three held-out observations, changing just
   the instruction with the sampling seed fixed moved mean absolute
   normalized commands by `0.0080–0.0106` before fitting and
   `0.0347–0.0477` after fitting.
   The four pre/adapted × red-on-blue/blue-on-red packages each scored
   0/10 on matched starts 10000–10009, mean length 120. The reverse-order
   scripted positive control completed at step 116 on seed 166. The
   intervention shows the package responds to language but did not show
   successful placement. Receipts: `smolvla-paired-*.log` and
   `reverse-arena-positive.jsonl` in the shared run directory.
- **Cosmo Small.** The initial `Mandred009/cosmo-wam-so101-cubes` metadata
  probe returned HTTP 401. The author's public
  `Mandred009/cosmo-wam-so101-stack91-dino` at
  `8c0ca708bd74c0edfea59729b08f84b6c45dcacd` lists MIT `vae.pt`
  (165,454,065 bytes) and `wam.pt` (204,569,451 bytes). Both artifacts were
  downloaded after approval and matched their advertised SHA-256 digests.
  The checkpoint loaded under `weights_only=True`; its stored weights are
  EMA inference weights with no optimizer state. Its architecture uses eight
  history, future and action steps, six joints and 896-dimensional language
   conditioning. The frozen image and instruction encoders are
   `facebook/dinov2-small@ed25f3a31f01632728cabb09d1542f84ab7b0056` and
   `Qwen/Qwen2.5-0.5B-Instruct@7ae557604adf67be50417f59c2c2f167def9a775`
  (88,249,960 and 988,097,824 bytes of weights, respectively).
  In the repository's 20 Hz SO-101 capture, `action` is normalized to joint
  limits and `processed_action` is the absolute target in radians.
  `observation.state` is `joint_pos_rel` (measured angle minus the task's
  default pose). It is not the absolute position expected by the Cosmo target
  calculation. On all 693 train frames, adding the Lab 3.0 task's named default
  joint positions reproduced the absolute recorded HDF5 state within `1e-6`
  radians (initial state for frame zero, preceding transition state thereafter).
  Subtraction in that absolute frame and conversion to degrees round-tripped
  to the recorded target; arm deltas were about ±8.6°, while the gripper
  approached ±100°. Retain the existing state fields for ACT. Cosmo needs
  explicit gripper mapping and timestamp-aware 20-to-15 Hz alignment.
  In a disposable view (train seeds 166, 168, 177, 180, 184, 186; test 9104),
  causal frame selection and the last joint target before the next observed
  frame produced native T/T+1 windows. The gripper endpoints 0 and 1.745
  rad map to 0 and 100; sampled arm offsets reached 13.36° in train and
  32.98° in the untouched test recording. NexuLibrary `f08364b` adds the
  read-only view, checks split isolation and produces the same frames, states,
  targets, masks and times as the probe on all seven recordings.
  The native frozen VAE, DINO and Qwen conditioned actual WAM/EMA updates.
  Four CUDA steps changed weights;
  on three held-out windows the native total objective changed from 4.29812
  to 4.29619 (action 3.04550 to 3.04508). A single 10-step DDIM policy
  sample took 24.62 ms; peak allocated CUDA memory over the probe was
  2,464,375,296 bytes. NexuLibrary `a4e742a` uses the
  [extracted native loss](patches/cosmo-native-objective.patch) at source
  `ef04d49b34ca7f656e33be885774912666a05823`. In the shared interpreter,
   NexuSession resumed 2 to 4 steps, changing raw and EMA weights after both
   fit stages. NexuLibrary `0fafdd7` exports the EMA, VAE, DINO and
   instruction in a caller-owned stateful `CompiledPolicy`. It runs a
   15 Hz command clock and replans every three model ticks with native
   DDIM inside the unchanged 20 Hz task,
   applies relative arm targets against the latest measured pose with a
   20° target offset cap, clamps to native limits, and uses the binary
   gripper and zero-order hold on intervening simulator ticks.
   The four-update package scored 0/50 (mean length 120).
   NexuLibrary `aae852d` reads either standard LeRobot or Lance directly
   without staging NPZ. All 586 native windows matched across the two
   video backends at `1e-6`; raw HDF5 and the video-backed view matched
   numeric actions, measurements, masks and instruction embeddings.
   The lossy-video latent and DINO values differ from raw capture.
   Direct Lance training resumed 87 to 174 optimizer steps with all
   three heads and EMA changing, no simulator imports, and exact next
   CPU/CUDA RNG draws after reload. Held-out native combined loss was
   `5.373581886291504`. Fresh-process package inference reproduced the
   native seeded DDIM chunk exactly and selectively reset one of two
   streams. Over 24 warmed two-stream simulator control calls, p50/p95/p99
   were 5.61/30.56/30.99 ms and peak allocated CUDA memory was 543,990,272
   bytes, excluding Kit. The 174-update package also scored 0/50 (mean
   length 120) on 10000–10049. Its package SHA-256 is
   `ef623980d35d7e321c71ca7cc90eb5bf7589882910ee21ef23c6236c3c9e8464`.
   World-mode evaluation restored seed 9104 at ticks 36 and 40 before
   replaying recorded lift, open-gripper miss and lateral nudge. For
   each start and branch, measured wrist RGB/joints at eight causal
   15 Hz horizons were paired with the corresponding relative commands.
   Conditioned mean pixel MAE was 0.1447–0.4003 and mean arm MAE
   19.09°–143.07°; copy-last was 0.0132–0.0432 and 5.01°–8.97°.
    Reversed and zero-delta predictions sometimes improved on true
    command conditioning, despite the real cube trajectories separating.
    Neither WAM beat the stationary image baseline on these starts. Neither
    adapter emitted object poses; the receipts contain actual cube trajectories
    and visual errors, with explicit arm prediction errors for Cosmo.

### Matched SO-101 control comparison

The forward-order Arena benchmark used six controls at 20 Hz and identical
starts 10000–10049. The fit cohort comprised six successful episodes (seeds
166, 168, 177, 180, 184, 186; 693 frames); seed 9104 was reserved for
offline checks and physical counterfactuals. The paired-instruction
SmolVLA run above used a separate fit cohort and the ten-start subset.
All rows below reached the 120-step horizon with 0/50 placements (95%
Wilson interval: 0–7.1% each). The four paired 0/10 scores have a wider
interval of 0–27.8% each. These intervals describe the sampled starts,
not independent training repeats or a guarantee of equivalent quality.

| Policy | Input and initialization | Fit updates | Model horizon / replan | CUDA p50 / p95 / p99, ms | Peak allocated MiB |
| --- | --- | ---: | --- | --- | ---: |
| ACT | Front + wrist RGB, joints; scratch | 26 | 8 / 4 at 20 Hz | 0.155 / 3.747 / 3.757 | 66.2 |
| ACT wrist | Wrist RGB, joints; scratch | 174 | 8 / 4 at 20 Hz | 0.157 / 2.518 / 2.564 | 65.6 |
| SmolVLA | Front + wrist RGB, joints, instruction; pretrained VLA | 4 | 50 / 4 at 20 Hz | 0.166 / 84.341 / 85.064 | 925.3 |
| LeWAM action-only | Front + wrist RGB, joints, two-frame history; scratch + calibrated VAE | 174 | 8 / 4 at 20 Hz | 0.816 / 9.712 / 9.943 | 19.1 |
| LeWAM joint | Same history and frozen VAE as action-only | 174 | 8 / 4 at 20 Hz | 0.827 / 11.124 / 11.890 | 19.1 |
| Cosmo | Wrist RGB, absolute joints, instruction, eight-frame history; pretrained DINO/VAE/WAM | 174 | 8 / 3 at 15 Hz | 3.450 / 25.453 / 26.095 | 481.0 |

The timings are 60 warmed single-stream `CompiledPolicy.step` calls per
package on one RTX 4080 SUPER, with CUDA synchronization and fixed
observations from seed 9104, without Kit or sensor transfer. Cached commands
and replan calls both contribute to the percentiles. SmolVLA's replan tail
exceeds the 50 ms simulator control period in this fixture. ACT wrist and
Cosmo share one camera and the evaluation action contract; their histories,
language inputs, pretraining and native action representations differ.
ACT, SmolVLA and LeWAM predict normalized arm/gripper commands; Cosmo
predicts relative targets and emits bounded native commands at the task
boundary. The WAMs' held-out prediction metrics above use their respective
modalities and horizons. Timing receipt: `so101-matched-latency-final.log`.

The wrist ACT brightness ablation replaced each of the six training
recordings with an episode-wide brightness variant (gains 0.889–1.137,
shared across both cameras). Frame counts, actions, measured joints and
timestamps were unchanged. All 99 held-out wrist frames, states and
actions matched the unaugmented reader exactly. The same seed, two
epochs and 174 optimizer steps yielded held-out loss `0.71213` versus
`0.74147` unaugmented. Both scored 0/50 placements with mean episode
length 120 on the frozen starts. This reduction in offline loss did
not translate to successful placement. Native SO-101 Mimic generation
is still open. Receipts: `act-wrist-brightness/{export,fit,arena}.log`;
package SHA-256 `5df967c6371401b2ad622f3542f1f56c9bdf13880cb3f385906214e5c0cf067a`.

### SO-101 placement diagnosis

The six-action native path can complete the task. Replaying the successful
seed-166 recording placed the cube in 116 Arena steps. The first front RGB,
wrist RGB and joint observations matched the capture exactly. Subsequent
worst errors over the replay were 0.000037 front and 0.00352 wrist mean
absolute pixel error on [0, 1], and 0.00181 rad maximum absolute joint
error. The feedback IK reference also placed on two of five sampled
benchmark starts. These controls distinguish the learned failures from a
broken command mapping, reset, or success predicate.

The wrist-only policy closed too early on the reproduced training start.
Extending training from 174 to 3,480 optimizer steps reduced held-out loss
from 0.74147 to 0.62478, but no rollout in the six-start check placed.
At seed 166 reset, the wide view had 35 red and 56 blue thresholded pixels;
the wrist view had 224 red and no blue. The closer front view yielded
260 red and 224 blue. Keeping six train episodes and changing just the
camera let ACT lift on the training start, but the five nearby benchmark
starts still produced no placements. A larger run with 19 successful
training episodes, one offline test episode, 6,800 updates, 24-command
chunks and replan stride eight also scored 0/50 in the maintained runner.
Elapsed time improved some grasps without producing a placement in six
diagnostic starts. Privileged ACT with live cube poses and time placed once
in 17 diagnostic benchmark starts. Grasp timing, control after a missed
grasp, and late release remain failure modes; poor viewing geometry alone
does not explain the zero placement rate. Initializing ACT's camera
backbone with cached ImageNet weights placed on training seed 166 and
one of eight diagnostic benchmark starts, but scored 0/16 on separate
Arena starts 10216–10231.

The ACT recipes now consume the exported episode partitions instead of
hard-coded episode IDs. A close-view capture carries a distinct image
feature key through export, fit and native evaluation, so a legacy front
view cannot be mistaken for the close view. The close-view recipe and seed
166 capture run through the same public commands as the wide-view recipe.
NexuLibrary `85a23a0` also adds `ppo_local.py` and
`arena_evaluation_state.py`. Both the diagnostic and the checked-in
single-GPU recipe fine-tuned the included imitation actor for 262,144
Newton frames and 4,096 optimizer updates. The checked-in recipe
exported a fresh package and placed on 4/8 Arena starts 10101–10108.
The diagnostic package placed on 25/50 of the matched benchmark starts
10000–10049 and 26/50 of the separate confirmation starts 10100–10149.
Its package SHA-256 is
`9214fcba1ebe6935cdd4c6dc6a0275bf417a38de5536a70acb7538560c349e31`;
the repeat's SHA-256 is
`f9d0e9910e5a7cf737ca63ec4b7a63992068a7faf31031e1fdfd99cee0e9a38f`.
Its actor reads simulated object state, joint feedback and elapsed time.
The same six commands, 120-step horizon, and native placement predicate
apply to both state PPO and ACT.

The diagnostic PPO package generated 20 successful close-view captures
from 32 separate seeds (1200–1231). The capture receipts include the
teacher package hash and native outcome. The 12 failures stayed in raw
capture storage and were excluded from the exported 18-train/2-test
episode split. Standard LeRobot and Lance agree on metadata across all
1,923 frames and on the two image views, joint state, command windows
and masks for the first, middle and last frame of every episode.
All 20 successful teacher traces switched the jaw at control ticks 26
and 86. ACT trained on that cohort for 5,425 updates and reached offline
loss 0.27939. On recorded inputs from the first train episode, its first
predicted command switched at ticks 21 and 82. In closed loop it lifted
the cube above 6 cm on none of eight diagnostic Arena starts. The
offline loss and the teacher's own success do not establish closed-loop
placement by the RGB learner. Repeating those eight starts with only
the jaw command replaced by the teacher's recorded timing still produced
no lifts. Giving ACT the elapsed control time on the same PPO cohort
produced lifts on two of eight starts, but no placements. The learned
arm approach and the transition from lift to settled release remain
failure modes. On recorded training inputs at matched control ticks,
swapping the close front frame across starts changed the first predicted
arm command by 0.092–0.196 mean absolute normalized units. Swapping the
wrist frame changed it by 0.011–0.033. The close-view policy uses image
information, but that sensitivity does not establish accurate approach
control on novel resets. Replacing the smoke-test transformer with the
full-size ACT model on the same PPO cohort and 5,425-update budget
reduced offline loss to 0.21021. It still scored 0/8, with a maximum
cube height of 4.72 cm among those starts. Package SHA-256:
`8a9afc1c3386d2e982e128f173643498ebee6b90950b2399c9ecca05e500fba8`.

Detailed receipts and rollout traces are in
`/tmp/opencode/so101-placement-fix/`.


 OpenSpec change: `add-episodic-physical-ai-learning-workflows`.
Checked the local heads and their tracking refs on 2026-12-04:

| Checkout | Branch | Examined revision |
| --- | --- | --- |
| NexuML | `feature/nex-212-add-reinforcement-learning` | `56e0d17e0e5d89c13c8ea3db4648ee5304ee5b45` |
| NexuLibrary | `cleanup/nex-212-library-configs` | `9fe2db0971286ac255d6fc79b894332d3280ccda` |
| NexuMLTutorial | `rg/robotics` | `6879a8565fa18c46b36e0597f8b26219e4664a42` |

Relative to the proposal's NexuML baseline (`84645885`), `56e0d17e` adds only
the proposal artifacts. NexuLibrary has untracked editor settings and
NexuMLTutorial has local README, editor, devcontainer and test work; these
are outside this audit.

## Gaps and owners

| Workstream | Existing seams and evidence | Missing or unverified at this baseline |
| --- | --- | --- |
| Data (NexuML and public library) | `DataSpec`/`DatasetSpec` → `NexuDataCreator` → `NexuDataset` or `SuperDataset`; `ExportBackend`/`export_data_module` → `ExportedDataset`; `LeRobotDataSource` opens finalized local v3 files and preserves episode splits by reader index. | No generic episode/stream feature contract, temporal view, native LeRobot/Lance export, or cross-backend parity/throughput. `h5py` in the lock is transitive, not a generic HDF5 dataset backend. |
| Capture (NexuML/public library; task mappings in NexuLibrary) | Isaac runtime owns simulation and TorchRL preserves transitions; playback and Arena media have distinct lifecycle. NexuLibrary's `robotics/so101/imitation.py` and its capture scripts validate joint-reach examples. | That capture is not a general multimodal writer or six-action manipulation dataset. Native recorder/Mimic handoff, replay, ROS MCAP and Isaac Capture adapters, augmentation and curation remain open. |
| Learning (NexuML/public library; concrete scenarios in NexuLibrary) | `CompiledPolicy` supports processors, action adapters, state and masked reset; `NexuRLLightningModule` owns PPO updates; `create_runtime_artifacts` builds offline policies through the existing learner. `PreTrainedModel` is a private single-tensor backbone wrapper. | Native ACT/SmolVLA/LeWAM/GR00T losses, verified continued SONIC training, visual PPO and distillation, timed chunks and multi-rate composition remain open. Backbone loading is not model/processor parity evidence. |
| SO-101 (NexuLibrary) | `configs/robotics/so101_{joint_reach,pick_place,imitation,arena}`; independent Arena adapter and archived results, including real updates and held-out reaching. | Arena evidence is five-action reaching. The pick/place example uses a six-action, imitation-initialized policy and separate task. No comparable from-scratch state/vision/distillation or ACT/SmolVLA/LeWAM manipulation proof. |
| G1 (NexuLibrary) | Native Isaac task/configuration seam is available; upstream Arena documents G1 whole-body controlled manipulation. | No G1 reference scenarios at the pinned NexuLibrary head. Exact 29-DoF and hand/actuator bindings, native PPO and tracking, simulation teleop data, controller/VLA adaptation and WAM feasibility need independent evidence. |
| Evaluation and tutorial (NexuML/public library, NexuLibrary, NexuMLTutorial) | `evaluate_policy` and `ArenaBenchmarkEnvironment` use fresh evaluation without a learner; ordinary Ray Jobs and independent replay already exist. Public tutorials 08 and 09 cover component authoring and CartPole. | Native manipulation suites on matching contracts, retained held-out episodes and metrics, independent local/Ray proof, and a public episodic walkthrough remain open. |

Applicable canonical boundaries: `arena-task-learning` (native suite owns
scoring), `isaaclab-rollout-collection` (reset/terminal and device semantics),
`so101-simulation-reference` (distinct reach and vial contracts),
`policy-package-evaluation` and `portable-physical-policy-deployment`
(inference versus training), and `physical-ai-workflow-acceptance` (evidence
scope). The active `add-isaac-physical-ai-backend` experience, imitation, VLA,
world-model and policy/evaluation specs overlap these seams. The active
`integrate-robotics-stack-and-teleoperation` teleop, G1 and hierarchical-control
specs also overlap; their hardware scope is separate. The active MuJoCo change
covers another simulator profile and is not required here.

## Regression baseline

Using the worktree `.venv` (Python 3.12, Torch `2.11.0+cu130`, TorchRL `0.14.0`,
LeRobot `0.6.1`) with CUDA masked:

```bash
.venv/bin/python -m pytest -q tests/data/test_smoke_scenarios.py \
  tests/core/test_{local_fit,session,reinforcement,cartpole_learning_scenario,lerobot_data,arena_policy}.py
```

Result: 169 passed, 2 skipped. The SO-101 sibling suite
(`test_so101_{arena,identity,imitation,native,placement}.py`) passed 118 tests
with 2 native GPU tests skipped. It used the documented library discovery
configuration for `/workspaces/NexuLibrary` in a temporary `HOME`; the initial
`PYTHONPATH`-only run could import components but did not register the private
`SO101Demonstrations` source in the clean inference subprocess. These are CPU
regressions, not native learning results for the new change.

The classical/post-fit baseline `tests/core/test_post_train_layer.py` also
passed. The two SO-101 GPU regressions passed separately with
`NEXUML_RUN_SIMULATOR_TESTS=1`: `test_so101_native.py` (PhysX reach) and
`test_so101_placement.py` (Newton cube stack). The placement test initially
failed on a local asset mirror missing the Seattle lab table; the pinned
NVIDIA route and cached SO-101 assets resolved it. Seed 162 verified the
recorded commands; seed 9104 verified the existing imitation actor. These
two placements establish native feasibility, not a held-out success rate
or a new from-scratch policy.

## Benchmark contracts

- Keep the existing five-action joint-reaching suite separate. The new shared
  SO-101 manipulation comparison targets NexuLibrary's
  `IsaacContrib-Stack-Cube-SO101-v0` task at revision `9fe2db09`: Newton MJWarp,
  100 Hz physics and 20 Hz control, six seconds per episode. The first five
  actions are normalized absolute joint targets in shoulder pan, shoulder lift,
  elbow flex, wrist flex and wrist roll order; the sixth is the native binary
  gripper command. Use the same `placement_success`/`cubes_stacked` release and
  rest predicate. Preserve the separate vial task and its relative-radian
  control contract. A new Arena manipulation suite must use the same physical
  scene and action contract before its results become comparable.
- Proposed held-out protocol for the shared cube-stack comparison: train with
  three distinct seeds (`17`, `43`, `97`), evaluate each eligible export on the
  same 50 home-reset cases (`10000`–`10049`), and report episode counts, success
  uncertainty and resets/failures separately from reward. No demonstrations,
  augmentation parents, checkpoints or tuning decisions use those evaluation
  cases. Keep descriptive comparisons when observation privilege or physics
  differs; use matched native baselines for causal comparisons. G1 locomotion,
  tracking and manipulation receive distinct cases when their native task and
  controller mappings are qualified.

## Runtime compatibility to verify

The workspace pins LeRobot `0.7.0`, Isaac Lab `3.0.0` and TorchRL `0.14.0`
at the root; published requirements retain their compatibility minimums.
A single generated `uv.lock` resolves separate Isaac and offline LeRobot
profiles. LeRobot needs `filelock>=4.2.1`; Isaac Sim 6.2 core keeps its
declared `filelock==3.25.2`. The scoped OpenCV provider substitution applies
to LeRobot by package name. `[robots]` selects Isaac and MuJoCo; use
`--extra lerobot-lance` in a separate environment for offline fitting.

Use the official Isaac Lab-Arena Git repository's `main` branch when it can
join the lock. A separate resolution probe fetched `main` at `a9ecd4a4`,
which includes the evaluator packaging fix absent from the older release
branch. Resolution still fails: Arena declares `websockets==16.1.1` and
Isaac Sim 6.2 kernel declares `websockets>=12,<15`. Resolving Arena with
the prebuilt Isaac workstation's dependency group instead of the Sim
Python distribution succeeds in a temporary lock. Its binary-only
install fails on the Git distribution; the graph also includes source-only
MoviePy 1.0.3 and nflows 0.14, and cuRobo from Git. No submodule or unusable
Arena profile was added to the workspace lock.

- Existing workspace lock and workstation image: Isaac Lab `3.0.0`, Isaac
  Sim `6.2.0.0`, TorchRL `0.14.0`. Retain the prepared Isaac lane and a separate
  simulator-free data/model consumer lane. Maintain the existing binary-only
  constraint for the Isaac image.
- [Archived Arena proof](../archive/2026-12-03-decouple-simulation-learning-and-evaluation/arena-native-evidence.md):
  Arena source `a2f421e918952ee139a9f1a7ef8f9b23047a99df` with Lab source
  `70ab24fec3eabf51222817db0cdb5a4e7133bd7e` and the Sim versions above
  qualified headless SO-101 reaching. The current Arena release branch at
  `71abf2b99a9501b21ab385982e32721230aeaa32` declares
  `isaacteleop[retargeters,ui,cloudxr]~=1.4.145` and a source-based Lab/Mimic
  group. Its G1 tasks and exact teleop/Mimic compatibility are unverified.
  The newer [Arena release source `bbb3f288`](https://github.com/isaac-sim/IsaacLab-Arena/blob/bbb3f2881aaa4c231224705169c987a879b617a1/pyproject.toml)
  reports version `0.4.0`, but still requires the source cuRobo pin,
  MoviePy 1.x and the `websockets==16.1.1` override against Sim's `<15`
  constraint. Keep the existing Lab/Sim pins until a compatible Arena
  runtime can reproduce the archived native result.
- [LeRobot v3 documentation at v0.6.1](https://github.com/huggingface/lerobot/blob/v0.6.1/docs/source/lerobot-dataset-v3.mdx)
  documents native local windows and links to the maintained companion Lance
  converter. `lerobot-lancedb` `0.3.1` (`40bcb659a52df5511cb1c8035b80775a2ff773a7`)
  declares LeRobot `>=0.6.0` and LanceDB `>=0.37.1b0`. The local CPU round
  trip now passes with PyPI LanceDB `0.42.1` and LeRobot `0.6.1`, pinned in
  the workspace lock. The test converts a three-episode recording, compares
  the exact H.264 payload bytes, checks decoded frames/actions/masks and reads
  a training batch in a spawned worker. Native SO-101 dataset and storage
  throughput evidence remain separate tasks.
- [LeWAM candidate](https://github.com/lukehollis/lerobot-lewam/tree/5639900ea73b9fd4c684eb7dd84c9af23bf3be5d)
  declares LeRobot `0.6.1`, Torch `>=2.7,<2.12` and NumPy `>=2.0,<2.3`.
  NexuML's workspace currently forces NumPy `2.3.1` for the Isaac stack.
  Qualify the offline consumer's generated lock separately from Isaac before
  selecting LeWAM; do not override the incompatibility by assuming it works.
- LeRobot `0.6.1`'s SmolVLA extra requires Transformers `>=5.4.0,<5.6.0`;
  the workspace overrides Transformers to `5.10.4`. LeRobot `0.7.0`
  changes that requirement to `>=5.22.0,<5.23.0` and requires NumPy `<2.3`.
  Neither is a qualified SmolVLA install on this workspace lock. The
  published SmolVLA config also loads `HuggingFaceTB/SmolVLM2-500M-Video-Instruct`
  during construction; qualifying the base card alone would not ensure
  a complete offline cache.
  LeRobot `0.7.1` development metadata still requires `num2words` for
  SmolVLA; `num2words`'s current upstream metadata still lists `docopt`
  as a mandatory dependency. The CLI parser is the packaging boundary:
  upstream can publish a `docopt` wheel or move it to CLI-only
  dependencies. An upstream [argparse proposal](https://github.com/savoirfairelinux/num2words/pull/623)
  would remove the dependency and is still open. No replacement
  package or metadata override was applied.
- Arena documents GR00T N1.6 with its G1 Whole Body Controller and a native
  simulated OpenXR Quest 3 workflow. The Arena checkpoint
  `nvidia/GN1x-Tuned-Arena-G1-Loco-Manipulation` at `629479fedb1cf97c2f11ddc49eed951c5b750139`
  lists 16.63 GiB across repository files. `nvidia/GR00T-N1.7-3B` at
  `373d34e2723d928870157d07dc216a19a624b5bb` lists 6.44 GiB of weights;
  that checkpoint does not establish a matching Arena controller contract.
- [SONIC's official source](https://github.com/NVlabs/GR00T-WholeBodyControl/tree/1e1ec4f5f27e6c3e03048f693bd7c60cce04afda)
  documents a 29-DoF decoder with a 64-dimensional motion token. The code
  is Apache-2.0; weights at `nvidia/GEAR-SONIC` revision
  `6733128a3d8a523b1418b06bca3cdf61c8b0987f` use NVIDIA's Open Model License.
  The standard PyTorch training checkpoint alone is 0.44 GiB; the low-latency
  and v1.1 variants are about 1.05 GiB each and have distinct observation
  contracts. Keep source, model revision and controller variant matched.
  `lerobot/smolvla_base` at `5e8d12a6e2975b0e5e5fce7c8caf47c371d257b6`
  is Apache-2.0 and lists 0.85 GiB across repository files. These are metadata
  checks; weights and compatible device/input paths remain unqualified.
- Local hardware reports an RTX 4080 SUPER with 16,376 MiB. No large asset/model
  downloads or rental were used. Availability of task assets, a supported
  human input path, and sufficient allocated GPU memory must be checked before
  claiming those runs.

After adding both raw episode writers, lineage and clock checks, and HDF5
intake, the broader dataset regression selection passed 121 tests; one
CIFAR data-dependent test skipped. The separately run
`test_export_bundles_a_config_only_environment` passed after supplying
the fixture's existing CartPole task and contract. The original fixture
failure reproduced on `ad88ef9a`, before the Lance implementation.

The HDF5 fixture proves aligned tensor and metadata export without a simulator.
Native replay evidence is recorded below.
Group-aware splitting, sensor clock rejection and selected-episode
normalization are available. Both native storage profiles recover original
timestamps, outcome metadata, split groups and typed physical action
semantics from the NexuML sidecar. A native reader cannot reassign an
exported held-out episode to training.

The ROS 2 MCAP reader was verified with `mcap` `1.7.0` and
`mcap-ros2-support` `0.5.7` on local CDR fixtures. The 20 Hz reference
actions, 50 Hz state and asynchronous camera stream retain their original
times. Both log time and header time work, and a camera frame slightly after
the current control tick is not selected. Stale samples and duplicate
recordings across splits are rejected. The result exports as standard
LeRobot. Isaac Capture-native input and recorded field data were not tested.

## Local storage benchmark

`scripts/benchmark_episode_storage.py` compared NumPy mmap and generic Lance
on identical 256-element vectors, and standard LeRobot and converted Lance
on the same 512-frame synthetic recording (two 64×64 RGB cameras, state and
action, 16 episodes at 20 Hz). Writes include finalization and the dataset
sidecar. Timed reads exclude two warmup batches; episodic windows include
three offsets per camera and for the action. The benchmark ran in one process
with Torch `2.11.0+cu130`, LeRobot `0.6.1`, LanceDB `0.42.1`,
`lerobot-lancedb` `0.3.1` and an RTX 4080 SUPER.

| Backend | Output bytes | Write (s) | Samples/s, 0 / 1 workers | Windows/s, 0 / 1 workers | Peak frame-read RSS MiB, 0 / 1 workers |
| --- | ---: | ---: | ---: | ---: | ---: |
| `numpy_mmap` | 5,890,709 | 0.040 | 28,565 / 39,289 | — | 1,117 / 1,870 |
| `lance` | 6,363,389 | 0.727 | 991 / 1,049 | — | 1,217 / 2,221 |
| `lerobot` | 1,460,143 | 1.966 | 519 / 477 | 362 / 303 | 1,313 / 2,315 |
| `lerobot_lance` | 1,479,684 | 1.007 | 1,039 / 1,047 | 766 / 758 | 1,415 / 2,569 |

With one worker, loader wait accounted for 85.8%, 99.5%, 99.4% and 98.8%
of the measured frame loop respectively. The GPU loop ran transfers and a
small tensor reduction, so these fractions measure input wait for this
microbenchmark. RSS sums the process and workers, including shared pages.
Single-pass timings include runtime initialization and filesystem cache
effects. They do not measure end-to-end training or native SO-101 camera
throughput. The benchmark qualifies local filesystem operation only; S3,
multi-host reads and object-store consistency remain unqualified. A separate
capability test confirms these three local-only backends reject S3 export
before setting up the data module or opening any client. Existing WebDataset
S3 handling is separate.

## Native ACT learning smoke

`tests/core/test_lerobot_data.py::test_native_act_fit_resume_and_export`
trained scratch ACT with LeRobot `0.6.1` using a local three-episode recording
with RGB, proprioception and two-step action windows. NexuSession updated ACT
parameters on both CPU and the local RTX 4080 SUPER, resumed the Lightning
optimizer/step state for a further epoch, and verified the native loss ignored
a modified padding target. Normalization drew statistics only from the
training episode. A fresh process blocked simulator imports and loaded the
exported graph after the recording was moved; action chunks matched. This is
synthetic integration evidence; the SO-101 camera task and closed-loop
benchmark are separate acceptance items.

The same fixture also exports a `CompiledPolicy` with a two-action replan
stride. It verifies sequential actions in a fresh process and checks that
a two-environment batch replans only the reset stream while the other
consumes its queued action. Policy-only restoration from the Lightning
checkpoint also reproduces the action without reopening the recording;
the checkpoint owns the training normalization tensors.

## Visual PPO and augmentation smoke

`tests/core/test_isaaclab_integration.py::test_native_ppo_placement[rgb-asymmetric]`
ran fresh RGB-only actor training for 128 native Newton CartPole transitions
on the local GPU. The critic used four state values; current and next values
stayed on the learner GPU. Removing privileged fields from the TorchRL
actor input preserved action log probabilities, and both sets of weights
changed. The symmetric RGB/Newton and state/PhysX comparisons also passed.
The CPU runtime regression separately checks that timeout bootstrapping
uses the pre-reset privileged state and evaluation never copies it out.

`ConsistentRGBJitter` is an on-the-fly training layer for normalized camera
frames or windows. Its fixture verifies a shared photometric gain across
views and times, unchanged action labels and identity in evaluation. Native
randomization and persistent variants remain separate work.

`OnlineDistillation` uses the ordinary collection loop and matches a frozen
teacher's actions on visited states. The CPU Pendulum fixture verified
resuming after interruption, unchanged teacher tensors, student updates and
standalone student inference. A local GPU run trained a native PhysX state
CartPole teacher for 128 transitions (8 optimizer steps), then a native Newton
RGB student for 128 transitions (2 optimizer steps). Fresh-process evaluation
of the exported student used seeds 10000 and 10001, with two native truncations
and mean return 0.0621. The reference scene ends after four control steps and
has no task-success metric, so this qualifies the integration rather than
policy quality on SO-101 or G1.

## Native HDF5 collection smoke

`tests/core/test_isaaclab_integration.py::test_native_recording_exports_frames_actions_and_outcomes`
collected two four-step Newton CartPole episodes using the native Isaac Lab
recorder and existing independent policy evaluator. The file contains
pre-action camera/state, command and processed action targets, reset state,
post-step dynamics state, rewards, and exact 60 Hz timestamps and truncation
flags. It contained no empty reset-only episodes. Standard LeRobot and its
Lance profile exported the recording from outside the simulator process
with exact state/action parity. Human teleoperation, Isaac Capture-native
import, and camera replay from image-free SO-101/G1 recordings remain open.

The same native recording drove a scratch ACT CLI run with four GPU optimizer
steps. Fresh evaluation of the exported chunked policy at seeds 11000 and
11001 completed two four-step episodes (native truncations, mean return
0.0569, no task-success signal). The run caught a singleton action vector
being squeezed by the native LeRobot reader; both profile readers now expose
the declared vector axis in an action window.

HDF5 boolean frame metadata also passes through both exports. An explicit
expert/correction eligibility column masks unsuitable action labels, omits
empty imitation windows, and removes those labels from action normalization.
The same data remains visible to a reader without the imitation filter.

The native HDF5 test also removed RGB from both CartPole trajectories and
restored all eight pre-action images bit for bit in a fresh Isaac Lab
process. Recorded commands, processed actions and timestamps matched
exactly. The derivative retained the parent recording identity through
offline export to both backends. Altering the second episode's clock
rejected the entire output. LeRobot video encoding is lossy: the two
backends decode matching images, while rendered-vs-original pixel parity
is measured before encoding. This qualifies the v1 native snapshot path;
SO-101/G1 replay and Mimic-generated episodes are tracked in their own tasks.

The collection fixture varied the slider offset through Isaac Lab's
native reset event. Both recorded offsets were distinct and within
`[0.25, 0.26]`; snapshot replay still matched their RGB images exactly.
For cheap persistent variants, the HDF5 fixture applies one seeded gain
across two cameras and all frames of a training episode, leaving camera
geometry, actions and clocks intact. It verifies source/variant grouping
and fails attempts to open variants in held-out splits. On-the-fly
`ConsistentRGBJitter` remains the training-pipeline option.

## Capture compatibility and regression qualification

[Isaac Capture v1.4.145](https://github.com/NVIDIA/IsaacCapture/tree/5bbe49d4c92746076196216c3f74e08ae509809a)
native tracker MCAP is a flatbuffer input log without robot commands, reset
snapshots or episode boundaries. The LeRobot data guide routes paired task
HDF5 and LeRobot exports through the existing adapters, and explains how
to record a new simulated rollout when only a tracker stream exists. The
ROS 2 CDR reader rejects a mapped non-CDR payload with that conversion
guidance. Its asynchronous camera/state fixture remains the real-format
test; no human capture was run.

The native collection test loads a complete policy package through the
independent evaluator before creating its HDF5 output. Trainer checkpoints
and optimizer state are absent from this inference package. The package
also evaluates directly through the existing runtime when recording is
disabled. The old packaged policies without action-chunk metadata still
follow their one-action evaluation path; typed bounds and physical
compatibility are checked as before.

The combined NexuML CPU selection (`pytest -q tests/core -m 'not slow and
not requires_data and not requires_simulator and not requires_system and
not requires_hardware and not requires_gpu'`) passed **1,872** tests with
137 deselected, including legacy export/data and independent evaluation,
through `ef4f006a`. The GPU synthetic supervised CLI smoke passed separately.
`npm --prefix docs run check` passed with Node `22.23.4`, including rendered links
and assets. The pinned sibling CPU and native SO-101 results above cover
the existing examples, before the new SO-101 recipes.

## Simulator-free ACT training via local Ray Jobs

At `ef4f006a`, a fresh worker environment from the existing `uv.lock`
(`sha256:f55eb2dd5b4cbd43ed94a0060b4718d4d8a867c7321c6215a41b06800798342f`)
used `uv sync --locked --extra lerobot-lance --extra ray --extra library`;
`find_spec("isaaclab")` returned `None`. Ray `2.57.0` ran on a loopback head,
one CPU and one GPU reserved for the job. `RayJobsSDKExecution` selected the
prepared worker interpreter and called the normal NexuML train CLI; no
simulator was needed for fit or export.

The worker read one four-frame training episode and one disjoint test episode
from the Lance export of the native RGB replay test. ACT ran two epochs, batch
size two and a two-action chunk, for four GPU optimizer steps. Native held-out
offline loss was `372024.125`; the training episode had zero sample action
variance, so this number is not evidence of policy quality. The job
(`raysubmit_Mvpd62VRWneSmBHC`) completed with both a trainer checkpoint and a
separate inference package
(`sha256:1384e540b411b7553eef4dfde6bba57b7513a8ceed33dcc5faeaa25c47de5e69`).
The restored HDF5 input was
`sha256:400a5da4afe8139ead5bbb2251f5ba300aebc469e6e0a7b673c323c4ec1a4150`.

The ordinary `nexuml evaluate PACKAGE --device cuda:0 --override
policy_evaluation.episodes=2` used the separate Isaac profile on seeds
11000–11001: two native truncations at four steps, mean return `0.05816`,
and no task-success signal. `nexuml play PACKAGE --device cuda:0 --viewer
headless --episodes 2 --seed 11000` executed eight transitions. These are
transport, export and execution checks. Remote stock-worker and viewer
qualification for this episodic workflow remain open.

## Offline policy dependencies and G1 WAM feasibility

WAM implementation is deferred. This keeps the open LeWAM integration and
training tasks in scope, with no further runs or downloads until there is a
reproducible candidate and matching closed-loop setup. LeWAM's native
calibration CLI also rejects a video-backed base dataset (`Calibration
requires image-backed base frames`); explicit train-only calibration worked
only in the scratch probe. GR00T 2 Turbo has no verified public runnable
release or matching Apple-to-Plate result here; its SONIC motion tokens
require a separately qualified controller and embodiment. The GR00T N1.7
VLA reference is independent of this deferral.

- **LeWAM:** Apache-2.0 candidate `5639900ea73b9fd4c684eb7dd84c9af23bf3be5d`
  installed in a scratch uv workspace with no Isaac packages, Torch
  `2.11.0+cu130`, NumPy `2.2.6` and LeRobot `0.6.1`. Its public import
  fails before model construction: `processor_wam.py` imports
  `lerobot.types`, while the package's own LeRobot pin ships
  `lerobot.lerobot_types`. Upstream `main` still points at this same
  revision. The pinned README says no trained checkpoints are published;
  train the native scratch model after the compatibility fix. Start with
  the upstream autoencoder/calibration/world-model stages and a fixture
  that verifies masked future-frame and action losses before a SO-101 run.
  In a disposable source checkout, changing only that import to
  `lerobot.lerobot_types` passed 28 upstream training, inference and
  lifecycle tests in the simulator-free environment. The upstream pin
  remains unchanged until that fix is available in an approved revision.
- **SmolVLA:** the same scratch workspace lock can resolve the model
  extra with Transformers `5.5.4`, but its binary-only sync fails
  because `num2words==0.5.14` depends on sdist-only `docopt==0.6.2`.
  The resolution also requires separating the published combined
  `robots` extra from LeRobot. No workspace dependency changes were
  applied. LeRobot `0.7.0` retains the same `num2words` requirement.
  Transformers `5.5.4` checks for it in the native SmolVLM processor
  constructor, so omitting a video input does not bypass this dependency.
  Pin [SmolVLA base](https://huggingface.co/lerobot/smolvla_base/tree/5e8d12a6e2975b0e5e5fce7c8caf47c371d257b6)
  and the [SmolVLM2 backbone and processor](https://huggingface.co/HuggingFaceTB/SmolVLM2-500M-Video-Instruct/tree/4cde9d208e19519c36917aa170fffc7e381aa0ad)
  for offline loading. Neither was present in the default local model cache.
- **G1 action contract:** [Arena 0.4.0](https://isaac-sim.github.io/IsaacLab-Arena/release/0.4.0/pages/example_workflows/locomanipulation/step_5_evaluation.html)
  records upper-body end-effector commands through `g1_wbc_pink`
  and runs N1.6 using `g1_wbc_joint`: upper-body joint targets plus
  lower-body WBC inputs. These are different targets. A bounded WAM
  experiment can start with one fixed-goal, stationary manipulation task
  and predict only its recorded upper-body joint/gripper commands, while
  the version-matched WBC holds a fixed lower-body reference. A separate
  locomotion experiment could predict velocity references if that
  controller's named input contract is qualified. Neither can consume
  SONIC's 64-dimensional tokens or replace the 29-DoF balance controller.
- **Data and compute:** LeWAM expects two context frames `[-1, 0]`,
  a command horizon `H`, and RGB targets `[H-1, H]` with padding masks.
  Start with one camera at a reduced resolution and `H=2`; keep the
  robot, controller, frame clocks and train/held-out episode splits fixed.
  State/action stats must come only from training. The available RTX
  4080 SUPER has 16,376 MiB; peak VRAM and inference latency could not be
  measured before the import failure. The first viable trial must
  measure batch-size-1 peak allocation and chunk latency against the
  selected task's control period before increasing cameras or horizon.
  There is no qualified G1 dataset with these controller targets here,
  so the conditional G1 WAM training/Arena trial did not run.

The prepared Lab installation has native flat and rough G1 velocity
task registrations. The stock rough task uses `G1_MINIMAL_CFG` and
`Robots/Unitree/G1/g1_minimal.usd`. The task-local asset caches did not
contain a G1 USD. The config names alone do not prove the required
29-body-DoF and hand/actuator ordering. No compatible live human capture
path was qualified, and Isaac Capture and Mimic were absent from the
prepared workstation Python environment.

## Optional Cosmos augmentation gate

The [Cosmos Transfer 2.5 repository](https://github.com/nvidia-cosmos/cosmos-transfer2.5/tree/2ff49d0717af02057ae79bc75c00fbff9da1b4e7)
documents a 2B robot multiview variant with synchronized head/left-hand/
right-hand RGB and per-view depth, edge, blur or segmentation controls.
Depth and segmentation require supplied control videos; the two-view
SO-101 contract is not the documented three-view model input. The code
uses Apache-2.0 and checkpoints use the NVIDIA Open Model License.
Published single-GPU 2B inference requires 65.4 GB VRAM; the local
16,376 MiB GPU is below that documented requirement. No compatible
remote endpoint, weights or larger allocation were approved. Leave the
optional adapter gated; a generated derivative would need exact frame
times/counts, matching camera geometry and visible robot/object alignment
checked against the original before preserving the action labels.

## NVIDIA G1 apple-to-plate reference

The [GR00T E2E simulation workflow v0.2](https://nvidia-isaac.github.io/GR00T-E2E-Reference-Workflow/v0-2/workflows/g1-static-apple.html)
provides a matching GR00T N1.7 checkpoint, data and AGILE controller for
G1 apple-to-plate. Use this as the N1.7 manipulation reference. Keep the
Arena N1.6 room-scale box task as a separate reference and SONIC as a
separate controller qualification.

- [Workflow runtime manifest at `eb48c112`](https://github.com/nvidia-isaac/GR00T-E2E-Reference-Workflow/blob/eb48c112abbf712b8fc6046e750effe24361528e/runtime.toml)
   pins Lab `3.0.0b2`, Sim `6.0.0.1`, Arena `0.3.0` at `785c24cc`,
   Isaac-GR00T `4b1dca9d`, and the Arena AGILE ONNX source at `7259792c`.
   This identifies the reference baseline; the project must still qualify
   the pairing on its Lab `3.0.0` / Sim `6.2.0.0` runtime.
   At that commit, [the policy server's upstream project](https://github.com/NVIDIA/Isaac-GR00T/blob/4b1dca9d88d2a0b9ea5a65aa61c82ff89f5c4f0e/pyproject.toml)
   requires Python 3.10 and PyTorch 2.7.1. NVIDIA runs it as a separate
   model process; the pinned server is not an in-process dependency of
   the NexuML Python 3.12 workspace.
- The [G1 robot config](https://github.com/nvidia-isaac/GR00T-E2E-Reference-Workflow/blob/eb48c112abbf712b8fc6046e750effe24361528e/configs/robots/g1.yaml)
  identifies `g1_29dof_with_hand_rev_1_0.usd` and the head camera calibration.
  The Arena recorder uses Pink IK and AGILE (`g1_wbc_agile_pink`).
  Policy preflight expects 31 state values, 35 model action values,
  a 40-step horizon and `robot_head_cam_rgb`. Arena exposes 43 state
  and 50 action values, so the upstream mapping must be reused and
  checked by named fields. Fixed-base recordings lack navigation and base
  height commands and require a different policy contract.
- [Same-scene checkpoint](https://huggingface.co/nvidia/GR00T-E2E-Reference-Workflow-SIM-G1-N1.7-AppletoPlate-Model/tree/d3075997eb71095238324746f0507f5d707cd895)
  `d3075997` lists 12.58 GB of safetensors. The accompanying
  [dataset](https://huggingface.co/datasets/nvidia/GR00T-E2E-Reference-Workflow-SIM-G1-N1.7-AppletoPlate-Dataset/tree/36234f4b48dad27f218d8e29ec7710ad5a90b48c)
  is pinned at `36234f4b`. The separate released checkpoint
  `nvidia/GN1x-Tuned-Arena-G1-Static-PickNPlace` at `db82a2a9` was
  trained in another scene and is suitable only for integration smoke.
  The published 25-demo HDF5 is explicitly incompatible with the
  current converter; use a compatible new recording or the converted
  LeRobot dataset. Headset input is needed for the documented human
  recording path, but not for checkpoint evaluation.
- NVIDIA's [installation guide](https://nvidia-isaac.github.io/GR00T-E2E-Reference-Workflow/v0-2/installation.html)
  calls for a 16 GB RTX GPU for simulation/recording and 48 GB VRAM
  for the tested fine-tuning recipe. Inference footprint for the published
  checkpoint plus the simulator was not measured on the local 4080 SUPER.

The 38.2 MB robot USD was fetched separately for local velocity tracking.
The first file checks were denied before the account accepted both access
forms. After acceptance, authenticated metadata requests for the first
Apple-to-Plate weight shard and the Cosmos weight file passed at their
pinned revisions with the same READ token. No model weights or dataset
were downloaded.

Both repositories have separate, automatically approved account access
forms. An account with both grants can use an ordinary READ token; a wider
token cannot grant access. The pinned [GR00T loader](https://github.com/NVIDIA/Isaac-GR00T/blob/4b1dca9d88d2a0b9ea5a65aa61c82ff89f5c4f0e/gr00t/model/modules/qwen3_backbone.py)
loads Cosmos Reason2 as the policy's vision-language backbone. Arena
placement scoring still uses the task's native contact and release predicate.
The [published download recipe](https://github.com/NVIDIA-ISAAC/GR00T-E2E-Reference-Workflow/blob/eb48c112abbf712b8fc6046e750effe24361528e/docs/_includes/artifacts/g1-checkpoint.md.inc)
excludes training state. Public file metadata reports 12.58 GB for the
three GR00T shards and 4.88 GB for the Cosmos weight file at
`9ce19a195e423419c349abfc86fd07178b230561`. These are transfer sizes,
not peak GPU memory.

The cached G1 USD passed a source-only contract check. Its 43 named
revolute joints exactly match both upstream joint declarations, with
29 body joints and 14 hand joints. The declared model state selects
31 upper-body/waist joints; the native leg controller owns the other
12. The configured head camera and chunk both match the published
evaluation recipe. This does not qualify simulator joint order, the
controller loop, or predictions from the checkpoint. Receipt:
`/tmp/opencode/episodic-g1-assets-mJA2hv/contract-preflight.yf96wf/result.json`.

The [pinned AGILE recurrent ONNX export](https://github.com/nvidia-isaac/WBC-AGILE/blob/7259792cf10803aab814d101134d493d24c8f22f/agile/data/policy/velocity_height_g1/unitree_g1_velocity_height_recurrent_student.onnx)
matched its published LFS digest
`c8e30ec353bbba464298aeb051963cee17e1f1a484081c726ebb1d7513570da6`.
The pinned Arena config's 29 input body joints and 12 output leg joints
are present in the cached 43-joint USD. ONNX Runtime 1.26.0 accepted an
80-value observation plus two `[1, 1, 256]` recurrent states and emitted
12 actions plus updated states. With a fixed synthetic standing
observation, recurrence changed the next action and zeroing both states
reproduced the first action exactly. All 500 timed CPU calls were finite
(p50/p95/p99 0.032/0.033/0.034 ms on one thread). This is inference-only
latency, measured outside physics; stability, joint ordering in the live
simulator, and end-to-end control deadlines are open. Receipt:
`/tmp/opencode/episodic-g1-assets-mJA2hv/n17-apple-checkpoint/agile-contract.json`.

The unified interpreter (ONNX Runtime 1.32.0) repeated the same
500-call controller check: p50/p95/p99 0.036/0.038/0.045 ms, same first
action range and exact reset. Arena `a9ecd4a4`'s current `g1_wbc_agile_pink`
code takes 23 raw values: two hand commands (indices 0–1), two wrist poses
(xyz metres and xyzw quaternions, indices 2–15), base planar command (3),
base height (1) and torso RPY (3). Its processed tensor contains 43 joint
targets. Pink IK asserts one environment and copies wrist/hand targets
to CPU. Those source declarations are distinct from the direct-joint
reference's 50 values and the GR00T checkpoint's 35 values. The AGILE-Pink
config also lists waist yaw as active unless locked, despite the adjacent
docstring saying otherwise. A live, recorded rollout must determine
the qualified mapping and actual rate before a fixed-base WAM variant
can train. A six-output SO-101 checkpoint cannot supply either G1
interface. No approved local Apple-to-Plate training cohort with aligned
Pink commands, processed joints, head RGB and success was available.

The [Lab 3.0 recorder compatibility patch](patches/apple-to-plate-lab30-recorder.patch)
applies to upstream workflow `eb48c112abbf712b8fc6046e750effe24361528e`.
It uses the shared runtime's headless camera settings, task and recorder
imports, and current Arena geometry-derived placement check for the
finite sample. With TF32 matmul, the measured wrist matrices deviated
from orthogonality by up to `8.8e-4` and quaternion validation produced
NaNs. IEEE matmul restored finite wrist observations and datagen pose
fields. Running the finite loop under `no_grad` also allowed the Arena
progress tracker to reset after warmup.

From the patched upstream checkout, set the shared Kit launch
environment as for the native CartPole check, add that checkout's `src`
to `PYTHONPATH`, then run:

```bash
"$NEXUML_PYTHON" record_lab30.py \
  --arena --arena_embodiment g1_wbc_agile_pink --teleop_device keyboard \
  --sample_steps 30 --sample_export --num_demos 1 \
  --dataset_file /tmp/opencode/g1-pink-hold.hdf5 \
  --sample_performance_result /tmp/opencode/g1-pink-hold-perf.json
```

`NEXUML_PYTHON` is the absolute path to the shared workspace's `.venv/bin/python`.
Two runs wrote identical 30-frame HDF5 exports (SHA-256
`1f23338aa0633d476990f8ac738db02505876755b1ab60dc02a88e6fa83876aa`).
Native layout `arena_g1_wbc_agile_pink_23d_v1` recorded 23 raw controls,
43 measured joint positions, and 43 processed targets identical to the
separately recorded `joint_pos_target`. Pre-step measured joints matched
the initial state and previous transition exactly. Each of the 30 head
RGB frames was distinct (`480×640×3`), the raw wrist quaternions were
unit XYZW, and both gripper channels remained open. The 200 Hz physics
and 50 Hz control/camera clocks produced 15.08 and 15.95 wall-clock
steps/s on the RTX 4080 SUPER, with 5,090 MiB observed at the peak of
quarter-second device process samples during the repeat.

The embedded upstream manifest reports that checkout's *declared*
runtime (Lab 3.0.0b2 and Sim 6.0.0.1). The actual processes used the
shared lock (Lab 3.0.0, Sim 6.2.0.0, Arena `a9ecd4a4`) and loaded the
same pinned recurrent AGILE ONNX from the cached upstream path. The
manifest's runtime section is not an environment receipt.

The generic HDF5 reader maps `camera_obs/robot_head_cam_rgb` (HWC) to
CHW via `channels_last`, and reads `obs/robot_joint_pos`, `actions`
and `processed_actions` directly. Both native LeRobot and Lance readers
reopened all 30 frames with matching decoded head RGB, bitwise-matching
numeric fields, 50 Hz timestamps derived from the native physics
period and decimation, and `success=false` in the test split. Offline
conversion used no Isaac imports. Receipt: `g1-pink-export.log`.

A second stationary check closed the left hand on ticks 5–14 and the
right hand on 15–24 while holding the wrist and base commands. The
live 43-joint order places left fingers at columns
`29,30,31,35,36,37,41` and right fingers at `32,33,34,38,39,40,42`.
Each hand's seven targets followed only its own flag (0 open, 1
closed); six targets changed, by up to 1.2 radians, and the measured
positions moved by up to 1.02 radians. The recording was finite and
retained `success=false`.

**WAM feasibility.** A first LeWAM scratch trial could keep the native
AGILE lower body and predict bounded wrist references and hand flags,
with the head camera and named joint observations in place of SO-101
inputs. Cosmo's released weights model six SO-101 relative joint
actions at 15 Hz. Reusing the visual encoders is a possible partial
transfer; its action head, normalization and timebase would need a new
G1 contract and fit. The sampled GPU memory above covers the simulator
and controller; it does not establish combined G1 WAM latency or
memory. Neither hold nor gripper-toggle clips contains a grasp or
successful apple placement. Both candidates still need a successful,
aligned demonstration cohort and a held-out placement replay; the
stationary checks do not qualify full-body control or justify fitting
to the smoke clips. Receipts:
`g1-arena-pink-{ieee,repeat}.{log,hdf5}`, the corresponding performance
JSON files, `g1-arena-pink-gpu-samples.csv` and
`g1-arena-pink-gripper.{log,hdf5}` in the shared run directory.

The existing GR00T checkout is `e29d8fc` (the Arena N1.6 reference), with
no ready interpreter. The pinned N1.7 server `4b1dca9d` requires Python
3.10 and `deepspeed==0.17.6` on Linux x86-64. PyPI lists only a source
archive for that version; no binary was found in the upstream release
or NVIDIA Python index. A compatible prebuilt server or binary dependency
set is still needed. The older N1.6 checkout is not a substitute.

## SO-101 scratch PPO reference smoke

NexuLibrary `c8fdb03` adds `configs/robotics/so101_pick_place/scratch.py`.
It reuses the six-action Newton task and native placement predicate, gives
only the critic the clock, and starts without the imitation checkpoint.
A one-batch GPU run (seed 17, 4,096 frames, 64 optimizer steps) exported a
trainer checkpoint and separate policy. The fresh evaluator used the recipe
as its native task definition and the package as its weight source
(`sha256:97744449fb66a3089a077fca2458dc5e2c81faa0e3f874dace5637b3b7cbc88e`).
Held-out seeds 10000–10049 reached 0/50 placements, all ending after the
120-step limit; mean return was 0.03126. This qualifies the new recipe's
execution and metric path; the planned training budget, native baseline
comparison and matching Arena benchmark remain open.

At the full 262,144-frame budget, each of three training seeds executed 4,096
optimizer steps. Fresh Newton evaluation used the same held-out seeds
10000–10049 per package. All 150 rollouts ended at the native 120-step limit:

| Training seed | Placements | Mean return | Inference package SHA-256 |
|---|---:|---:|---|
| 17 | 0/50 | 3.25561 | `0f3c5f7de1c672b764835d7e866afbbcdc7a3a86945d65c3e071c8d90a1ebdaf` |
| 43 | 0/50 | 2.96436 | `adb77a79e5969a98bda0aaf5293fd780454809e600e453c3202db0b6f40cb6c4` |
| 97 | 0/50 | 3.05241 | `d9ed8c2e4277332dddfb405b5c31da8b968d5d194326a9c19d8fc87ccf2ef77d` |

These policies are a scratch baseline, not successful placement experts.
The historical five-action joint-reaching RSL-RL comparison is a different
task and does not qualify as a matched placement baseline.

NexuLibrary `f2491f6` adds the six-action RSL-RL `5.5.1` comparison in
`configs/robotics/so101_pick_place/rsl_baseline.py`. Both learners use the
same native scene, reward, reset seeds, actor/critic inputs, widths, episode
limit and total frames. RSL-RL uses a clipped Gaussian and a joint optimizer;
NexuML uses a squashed Gaussian and separate learner optimizers. The
upstream runner observed 2,048 optimizer steps per seed and changed actor
parameters. Each exported native RSL-RL actor scored 0/50 placements and
reached the native time limit on every held-out episode.

| Training seed | RSL-RL mean return | RSL-RL policy SHA-256 |
|---|---:|---|
| 17 | 2.84142 | `d8c7ce2f79fb356d9e553cab417e2f1dbcc690e60d73ebb566aacc25a9128b1a` |
| 43 | 2.76178 | `49812c4dacadedf943e87663cc0b95eed6147e027134263641e0378866e30943` |
| 97 | 2.96616 | `b8966ab2df20ef7017ebd4e4602011518374175d798351a790a51f778a5de162` |

Both learners failed the placement objective at this budget. Reward
differences do not establish grasp or placement quality.

NexuLibrary `abd5f7c` adds independent front-RGB/proprioception PPO and
online visual distillation with the seed-17 state policy as teacher.
Each visual learner used 262,144 frames and changed both visual encoder and
action-head weights. The distillation trainer's teacher weights matched the
input artifact bitwise. Each package reloaded without the critic's privileged
inputs and ran native evaluation on seeds 10000–10049. All three reached
the 120-step limit with 0 placements. The task runs at 20 Hz.

| Policy | Optimizer steps | Placements | Mean return | Forward p50/p95/p99 (ms) | GPU allocator peak / process RSS (MiB) |
|---|---:|---:|---:|---:|---:|
| State teacher | 4,096 | 0/50 | 3.25561 | 0.311 / 0.338 / 0.355 | 22 / 1,283 |
| Camera PPO | 4,096 | 0/50 | 2.01859 | 0.388 / 0.421 / 0.441 | 22 / 1,363 |
| Camera student | 64 | 0/50 | 1.39635 | 0.399 / 0.426 / 0.436 | 22 / 1,363 |

Forward measurements use 250 synchronized batch-one calls after 50 warmup
calls on the RTX 4080 SUPER, excluding simulation and image acquisition.
Camera PPO package SHA-256:
`175412ddc33ab77dc4f88c660304a16cfde64a59c2d16b093eb7c8460aaf2754`.
Camera student package SHA-256:
`1afdbbc87df26ba55290a88b708b08689a4a839053de3cf6591076db5b82a3ec`.
These establish learning and deployment behavior; the placement task
remains unsolved at this budget and Arena scoring remains open.

The prepared Lab 3.0/Sim 6.2 interpreter has neither Arena nor cuRobo.
The existing Arena source checkout at `a2f421e` has no runnable
environment or matching container; its offline frozen binary admission
fails at the editable Isaac Lab submodule. The existing reach suite
still has five actions. It cannot score these six-action placement
packages without a compatible runtime and matching Arena composition.

## Public CartPole episode tutorial

NexuMLTutorial `b3f459e`, run against NexuML `82042289`, provides
`tutorials/10_episodic_cartpole.md`. `examples/cartpole_episodes.py` collected
six native 16-frame RGB/state episodes (96 total), then exported standard and
Lance LeRobot from the independently synced offline environment. The two
readers returned 64 training frames and the same two-step action shape and
`[False, True]` mask at the first episode boundary. Recording SHA-256:
`a95f415aa409c7c3f06257d9be2d49f6c87747af38e8f8ead0345a9f9aac1b57`.

`examples/cartpole_imitation.py` performed 16 GPU optimizer steps locally and
through local Ray Jobs (`raysubmit_qci7bGSPXXpGfKsv`), each with held-out
offline action MSE 1.06591 and separate trainer and inference artifacts. A
fresh native evaluator loaded each policy and completed seeds 11000–11001
with matching mean return 0.05427 and two native truncations. The local
package also loaded with LeRobot and Lance imports blocked. Scripted force
sweeps qualify the public workflow, not learned balance; the independent
evaluator uses the public native scene, with Arena setup documented separately.

Remote stock-worker job `raysubmit_h37zqNsGYDMsua6Z` reached locked setup
and failed because `uv sync --offline` could not find the pinned torchaudio
wheel in its worker cache. After download approval, `raysubmit_1KeV9xbtN4UUMiNa`
installed binary dependencies from the workspace lock and confirmed
CPython 3.12.13, Ray 2.57.0, PyTorch and torchaudio 2.11.0+cu130, CUDA on
an RTX 4070, and no Isaac Lab installation. Its fit reached the Lance
RGB decoder and failed to load TorchCodec: the stock cu128 worker exposes
NPP 12, whereas the cu130 TorchCodec wheel needs `libnppicc.so.13`.
Shared FFmpeg libraries were also absent from the system loader cache.
The standard LeRobot export uses PyAV and completed 16 GPU optimizer steps
in `raysubmit_1Uw9MaTUuXjFiCLD`, with held-out offline action MSE 1.06591
and separate trainer and inference artifacts. These results do not qualify
Lance RGB on the stock worker.

The ordinary `uv sync --locked` path, including the workspace editables,
repeated the 16-step CUDA fit as `raysubmit_7jMBcEJEk499tY3J`. The artifact
was retrieved and its SHA-256 verified
(`62d9e2e682444d1092ce46f4b99065be6c3bb867dca4a5209715122ad700ed2d`).
Fresh local Isaac evaluation completed seeds 11000–11001 at mean return
0.05427 with two native truncations. NexuMLTutorial `d19dbd3` now defaults
to standard LeRobot for the same local and stock-worker training path;
it still exports both formats and demonstrates both readers.

The same package was evaluated on a separate short-lived Kubernetes Job
using the already cached Isaac workstation image and NexuML source at
`7b807f11`. Fresh remote headless evaluation reproduced the local return
and both native truncations. A separate read-only `nexuml play --viewer
viser` ran 3,600 native ticks and exited cleanly. The browser connected
to its WebSocket through a loopback Kubernetes port-forward. The first
browser had no WebGL. A second Job using NexuML `197a9b59` and the same
cached image and package repeated the unchanged headless score, then ran
5,400 native playback ticks. Chromium on Xvfb with SwiftShader rendered
the cart, rail, and pole over the forwarded WebSocket. No viewer or
recording was attached to scoring. This qualifies remote CartPole
playback; the Arena live viewer is separate. Receipts:
`/tmp/opencode/episodic-cartpole-tutorial-bAUBZY/viewer-webgl.log` and
`/tmp/opencode/episodic-cartpole-tutorial-bAUBZY/stock-viewer-live.png`.
NexuMLTutorial `2f092a0` adds the separate playback command to the
public recipe. A fresh run of that revision fit for 16 GPU steps without
Isaac installed, reproduced the same headless return in Isaac, and
served Viser while running 16 native ticks through the documented command.

NexuML `ee1ec2ba` repeated stock-worker training with the new workspace
lock (SHA-256 `817fec29a8a60de9c3ecfc65a438fae6bca355923790612e2006dce9d349117c`).
Job `raysubmit_azk2GD1XhT6HDYHd` synced `library`, `lerobot-lance` and `ray`.
It installed third-party dependencies with `uv sync --locked --no-build
--no-install-workspace`, then installed the two workspace editables.
On the RTX 5080 it confirmed LeRobot 0.7.0, Ray 2.57.0, Torch
2.11.0+cu130 and no `isaaclab` or `isaacsim` import. The unchanged standard
LeRobot tutorial fit made 16 CUDA updates and returned test action MSE
1.0659136772155762. Retrieval job `raysubmit_AuSudguYPjHTVWBy` verified the
2,725,467-byte package SHA-256
`45ac024df5927f831285ba3433919d4f61586a359d04447b03ad6ef108547138`.
Running `python -m nexuml evaluate PACKAGE --device cuda:0 -O
policy_evaluation.episodes=2` in a fresh Isaac Lab 3.0 process gave the
same mean return `0.05427443375810981` and two native truncations at
four steps for seeds 11000–11001. This repeat used the standard PyAV
reader. Receipts: `/tmp/opencode/episodic-lerobot07-ray.sw74zl/`.

## SO-101 dual-camera episode capture

NexuLibrary `b29d919` adds `capture.py` and `episodes.py` in
`configs/robotics/so101_pick_place/`. The command replay on seed 162
placed the cube in 97 steps; the existing imitation initializer placed on
seed 9104 in 99 steps. The scratch PPO policy recorded separately at seed 164
and reached the native time limit without placing. No benchmark seed entered
collection. Copying the seed-162 commands to seed 163 ended without native
termination, recorded as an incomplete rollout with an unknown outcome.

The renderer must refresh the mounted wrist's pose. With that enabled, its
position changes by up to 17.6 cm along one world axis in the seed-162
episode. The native regression checks placement, wrist motion, changing RGB,
clock and action alignment. Both exports were opened with the maintained
reader. On the 194-frame success/incomplete pair, sampled RGB, calibration,
actions and action-window padding were identical across LeRobot and Lance.
Raw and processed actions match the native recording numerically; RGB is
encoded once and carried forward by the companion converter. The independent
offline ACT candidate uses the two successful episodes (196 frames total).

The seed-162 train-only brightness variant used a shared gain of `1.025019`
for both cameras, preserving calibration, timing and native controls exactly.
Both exports reopened with 194 train and 99 test frames. Assigning the
original and variant to opposite splits failed without publishing output.

Isaac Lab 3.0's installed SO-101 registry has the cube-stack joint,
absolute-pose IK and leader-arm teleop tasks. The IK path accepts xyz,
XYZW orientation and analog gripper closedness; it cannot be appended to
the recorded six-action joint data by shape or field-name substitution.
The installed Mimic registry has Franka stacking and G1 absolute
loco-manipulation, but no SO-101 stack entry. A SO-101 integration needs
its own task-space mapping and a qualified replay of the converted
targets. Human capture still requires a compatible input device.

The [pinned Isaac Capture quickstart](https://github.com/NVIDIA/IsaacCapture/blob/5bbe49d4c92746076196216c3f74e08ae509809a/docs/source/getting_started/quick_start.rst)
documents desktop-browser controller emulation through IWER and CloudXR,
so a physical headset is unnecessary for that route. The Lab 3.0
`teleop` extra on Python 3.12 cannot install binary-only because
`isaacteleop[ui]` pulls `imgui[glfw]==2.0.0` without a usable wheel.
The documented SDK-only `cloudxr,retargeters` extras and
`dex-retargeting==0.5.0` did resolve a binary-only scratch plan with the
prebuilt Isaac workstation group, changing Pinocchio from 4.1.0 to
3.9.0. The full Sim pip profile still fails the binary check at
`idna-ssl==1.1.0`. No ready CloudXR runtime or accepted EULA was found
for this test, and the wheel-provided `isaaclab teleop record` launcher did not
find its recording script; use the version-matched upstream script for
qualification. Human recording, replay and Mimic generation remain open.
Resolver receipts: `/tmp/opencode/nexuml-xr-wheel-plan.7J7bnm/`.
The shared runtime now installs `imgui` under the approved build exception.
The installed SO-101 registry still lacks a Mimic task, and the desktop
CloudXR input/runtime remains unqualified.

NexuLibrary `ebc3be1` adds `capture.py --scripted`, using the native SO-101
IK controller with live object feedback and the existing normalized
six-action interface. The seed-166 GPU capture placed in 116 native steps;
seeds 165 and 167 reached timeout without placement. Failures are retained
as separate recordings. The successful trajectory
(`sha256:8335a4359fc3c00950ece379e41396f60326bf1c7a98262a67ead1f8990b1fd0`)
and the separate seed-9104 test recording were exported in both formats.
A simulator-free process confirmed sampled RGB/calibration and action-window
parity, exact commanded/processed actions and the original 20 Hz clock.
The native regression also repeated the scripted placement without a
replay fixture. This does not qualify human teleop or Mimic.
NexuLibrary `d9dd140` marks new captures on native benchmark seeds
10000–10049 as test-only in the recording itself. Separate collection
seeds remain eligible for review and training.

The simulator-free HDF5 regression exercises a failed episode with distinct
proposed, commanded and executed actions and a separately approved correction.
Both native exports preserve independent imitation, dynamics and reward
eligibility, outcomes and intervention intervals. The imitation reader masks
unapproved actions and normalizes only approved training targets. A marked
benchmark is rejected from the HDF5 training split, and the LeRobot reader
rejects attempts to reinterpret its recorded test split as training.

HDF5 SHA-256: seed 162
`e8fb6af73fac125310749016bb5135dd890ff52ab6099c817bc1a1828236ddfa`;
seed 9104 `82976b9dc340658f5d21a90b09cac2b37bab1b0583340cefbda81b17c05150af`;
PPO seed 164 `2b82b49ce7e7b3f51e78c1f53c1407b15e3e74852c1f1e1c5dc09bd514b9774e`.

## SO-101 ACT from scratch

NexuLibrary `4d5cae8` (`configs/robotics/so101_pick_place/act.py`) and
NexuML `a66828d4` use native ACT with current front/wrist images and
joint state, an eight-step action target, and a four-step replan stride.
The portable adapter clips only finite commands to the shared task bounds.
The simulator-free environment trained on seed 162 and scored offline on
seed 9104, using a local Lance export of the two successful captures. Two
GPU epochs gave 26 steps and held-out native ACT objective 0.99219. A
separate interrupted run resumed from step 13 to 26, changed the action
head on both passes, and ignored modifications to padded target actions.

The exported package (`sha256:b344371a93b30360cc8e309deaea8ffb5846e30770a90a6824b51ea435004547`)
ran 50 independent native Newton episodes on seeds 10000–10049 with the
dataset root absent. It reached 0/50 placements; mean return was 0.78044
and every episode reached the native 120-step limit. This qualifies the
offline-to-native workflow on a small corpus. Matching Arena evaluation and
quality comparisons remain open.

A separate clean offline process loaded this same ACT package and checked
two-stream action and replan parity across selective reset without invoking
Isaac, Ray or Lance.

With the one-line LeWAM import fix applied only to scratch source, a CPU
probe read the same two-camera Lance export with two observed frames,
two future frames and four action steps. It changed autoencoder weights,
recalibrated from each unwindowed train frame once, then changed both
native action and future prediction heads. The held-out sample returned
finite native action/world objectives of 1.18691/0.69976, and the same
policy produced a finite action chunk and action-conditioned
RGB predictions for both cameras. This is native source compatibility
evidence; the ordinary locked dependency, NexuSession adapter and
closed-loop LeWAM evaluation remain open.

A paired ACT check replaced only the seed-166 training RGB with a
train-only brightness variant (seed 7, amplitude 0.15, applied gain
1.037529). Both fits used the same 116 action/state frames, 30 GPU
optimizer steps and the unchanged
seed-9104 offline test episode. All 99 RGB/state samples and action windows
in the test episode were identical across exports. Held-out ACT loss was
1.65465 for the original and 1.66453 for the variant. Fresh Newton scoring on seeds
10000–10049 gave 0/50 placements for each, all native timeouts; mean
returns were 1.09547 and 1.08989. This small, paired check does not
establish that visual augmentation improves or degrades placement.
Inference SHA-256, respectively:
`757bfef3a42a3071dd781368fe4584a6458693dfd028a1555af2ebbac1b07f87`,
`3fff2606b1803d0f22d0ec66f23ea9c69af3853d91ba89b6b76bfb2348988520`.

An independent scripted collection on seeds 168–173 produced one native
placement (168, 113 frames), four incomplete episodes (169–172), and one
native timeout (173, 120 frames). A second ACT comparison used training
seed 166 alone (116 frames) versus 166 and 168 (229 frames). Both used the
same seed-7 model initialization, 300 GPU optimizer steps, and the same
99-frame offline test episode (9104). Both storage profiles reproduced
the sampled RGB, state, action windows and masks. Held-out ACT loss
was 1.60233 versus 1.38783. Fresh native Newton scoring on seeds
10000–10049 gave 0/50 placements and 50 native timeouts for each,
with mean returns 1.17433 and 1.20599. The second demonstration improved
the offline metric in this pair; placements did not improve.
Inference SHA-256, respectively:
`9643e9edae82c0cd1b7eda7ce74a180f04cd40e08716f5cd7ead09f79983f6cf`,
`0de3730eb2914d45e383f84bc3cb232a8b65a6de045910b594e9f747849e9f7b`.
Commands used `capture.py --scripted`, `episodes.py` and the existing
`act.py` recipe with explicit split IDs, `training.max_epochs=25` and
`training.max_steps=300`. Receipts:
`/tmp/opencode/episodic-so101-cameras-c2841B/scripted-cohort.Jf7LeY/`.

The completed failure (seed 173) was exported independently using
`HDF5EpisodeSource.curation`. Both readers preserved 119 valid dynamics
anchors, 120 reward labels, and zero eligible imitation targets.
The last row has no recorded successor; it was excluded from dynamics.
Both readers rejected the failure-only export as a source of imitation
normalization statistics. Incomplete runs were kept separate from both
exports. The benchmark episodes did not enter either collection.

NexuLibrary `2933fd2` extends `capture.py --policy` to existing exported ACT
and visual PPO policies with the six-action Newton stack contract. The
recorder preserves raw front/wrist frames and calibration while the
package receives its original normalized RGB. Separate collection seeds
174 (ACT) and 175 (visual PPO) each produced 120 native steps and one
timeout. Both formats reopened with 240 rows, 238 dynamics anchors, 240
reward labels and zero imitation eligibility. The readers agreed at both
episode boundaries on sampled RGB, state, actions and masks. The native
placement/recording regression passed all six tests. Receipts:
`/tmp/opencode/episodic-so101-cameras-c2841B/{act-feedback-174,vision-feedback-175,check_feedback.log}`.

A second independent scripted collection on seeds 176–191 produced
four placements (177, 180, 184, 186), six timeouts and six incomplete
episodes. Adding the four placements to seeds 166 and 168 produced 693
training frames. Both formats reopened with the same 99-frame held-out
offline episode (9104) and exact sampled RGB/state/action/mask parity
at all seven episode boundaries. Neither the unsuccessful captures nor
any of the native benchmark seeds went into fitting.

The locked LeRobot 0.7 comparison exposed a package portability bug:
ACT's original pickle carried a LeRobot training load hook unavailable
in the existing Isaac runtime. NexuML `4e33ac66` saves the native ACT
action path and normalization as a Torch graph inside the same policy
package. The learner and the checkpoint still use the native masked
objective. The export can be re-created from the saved checkpoint.
Clean-process CPU and CUDA tests block LeRobot and simulator imports
and check batch and selective reset parity. A package-only native rerun
with LeRobot imports blocked reproduced the six-demonstration policy's
0/50 placements and 50 timeouts (mean return 1.40773).

Both ACT fits made 300 CUDA optimizer steps on LeRobot 0.7; the
two-demonstration fit (229 frames) was re-exported from its step-300
checkpoint after the fix. On the common offline test episode, loss
improved from 1.43756 to 0.73871. Each policy placed 0/50 on fresh
Newton seeds 10000–10049 with 50 timeouts; mean returns were 1.07522
and 1.38152. Arena and learned placement remain unqualified. Package
SHA-256, respectively:
`d8a285dbb92927f6c0198d494c2cbdc7961cf116f73ec10a0e5254c114734a4d`,
`a7d7b0d5ce17f873bcde162ac80b5a1ed36037724d49b88519b580cb14e5a45c`.
Commands and receipts:
`/tmp/opencode/episodic-so101-cameras-c2841B/scripted-expansion.vEi0vH/`.

The Arena Python bridge now validates package-owned inputs against their
raw sensor declaration before handing them to the policy processor.
`tests/core/test_arena_policy.py` checks the resulting history and chunk
sequence on two streams, including one selective reset. This is bridge
regression coverage; six-action native Arena scoring remains open.

Arena `main` resolved to `a9ecd4a49ac09e4562490e86cbcf1b05ac180e2b`.
Its own installation guide specifies Lab 3.0.0 and Sim 6.2.0, with
editable source and a toolchain for dependencies. The pinned
`websockets==16.1.1` conflicts with the Sim pip kernel's `<15` constraint.
Against the prebuilt Isaac workstation, the scratch 460-package lock
resolved but a binary-only sync rejected Arena's Git distribution.
cuRobo v2 is also Git-only there; the locked MoviePy 1.0.3 and nflows 0.14
have no wheels in that graph. No Arena wheels were listed on PyPI, the
NVIDIA Python index or GitHub releases. The CI image is in NVIDIA's staging
registry; no accessible image or local Arena runtime was found. The
official Git URL and `branch = "main"` remain the intended source once
the binary-only runtime can be qualified.

## G1 native flat velocity tracking

NexuLibrary `e7ce222` adds `configs/robotics/g1_locomotion/`. It uses
the 38.2 MB GR00T reference USD (SHA-256
`a7a2bab76981d19a1d76adecdfffec9b52afa34df9ba8e288ccedf410d3ce6bd`).
The local USD has 29 body joints and 14 hand joints, and no external
composition dependencies. The scenario fixes the action order by name,
holds the hands at default targets, and uses the native joint-position
controller at 50 Hz on Newton MJWarp. The stock minimal-robot contact
capacity and 0.5 rad action scale were inadequate on this asset;
the qualified configuration uses 64 contacts per world and 0.25 rad.
The native probe ran 400 steps each with zero, half-range, and full-range
random actions over 64 environments with finite rewards.

Both learners trained with seed 17 for 262,144 frames and evaluated fresh
episodes 11000–11049 with the same asset, task, cadence and bounds.
The upstream comparison uses its native `G1FlatPPORunnerCfg` on the same
customized asset and frame budget; architectures and optimizers differ.

| Learner | Optimizer steps | Falls | Mean steps | Mean return | Terminal planar error (m/s) | Terminal yaw error (rad/s) |
|---|---:|---:|---:|---:|---:|---:|
| NexuML | 4,096 | 50/50 | 130.22 | -7.26197 | 0.71564 | 1.71908 |
| RSL-RL 5.5.1 | 1,280 | 50/50 | 145.62 | -8.94124 | 0.68102 | 1.32241 |

NexuML package SHA-256:
`a2930a6fd77673552aa0190ddae72faa89c68995cf9d586f85f23d9dd6e5310c`.
RSL-RL exported actor SHA-256:
`ea2ee7c8348344650edcc3eed89c779aa1526699590e55a1f9e9684718fa77c1`.
Neither trained stable walking at this budget. This is native velocity
tracking; it does not qualify motion tracking, SONIC or G1 manipulation.
The shared workspace interpreter independently reloaded the longer PPO
and student packages on the same 50 starts. Both fell 49/50 times; mean
returns were −7.00861 and −7.49352 respectively. This requalifies their
inference path under the shared lock.
The maintained [G1 whole-body motion-tracking task](https://github.com/isaac-sim/IsaacLab/commit/dadafc683a5fdbde76e7bb51f76821143bbdfc1a)
now exists on the Isaac Lab 3.1 release line. It uses a separate 29-joint
asset without dexterous hands and a `MotionLoader` absent from the pinned
3.0 runtime. No 3.1 wheel was listed on the official NVIDIA or PyPI
indexes at this check. Qualify its separate asset/action mapping against
the NexuML profile before recording motion metrics.

NexuLibrary `aefa625` makes the RSL-RL comparison reproducible and counts
actual optimizer steps. The verification repeat again completed 1,280
steps and fell in 50/50 episodes (mean length 136.46). A longer NexuML fit
at 2,097,152 frames and 32,768 optimizer steps fell in 49/50 episodes
(mean length 173.82, mean return −7.28901; terminal planar/yaw errors
0.62883 m/s and 1.41371 rad/s). Long-run inference SHA-256:
`1deffc57af77847b1e8973104597c478e6a2106b6106adf58fe4f2122e30de47`.

NexuLibrary `0d7d20b` distills that longer-run teacher into a policy
with 96 inputs that omit privileged base linear velocity. The frozen
99-input teacher remained bitwise unchanged. Training was interrupted
after update 1, then restarted in a fresh process and completed 64
updates over 262,144 total frames. Student parameters changed on both
sides of the checkpoint. Independent evaluation on seeds 11000–11049
loaded the exported student without the teacher checkpoint: 49 falls,
mean length 187.76, mean return −7.49784; terminal planar/yaw errors
0.75048 m/s and 1.38685 rad/s. A separate two-episode check also loaded
the package without a scenario file or teacher environment variable.
Student inference SHA-256:
`d8f13ce5dc1bcfe5e8391ffaf60891fb01872b690e6051a04d154920c35d5396`.

## Current acceptance status

The checklist in [tasks.md](tasks.md) records complete tasks. The partial
results below were verified against NexuLibrary `2933fd2` and NexuMLTutorial
`2f092a0`; earlier runs retain their own revisions above.

| Workstream | Verified evidence | Unverified or blocked |
| --- | --- | --- |
| Data | Standard LeRobot and converted Lance exports reopen locally with matching windows; LeRobot 0.7 stock Ray fits from standard LeRobot and exports a policy independently scored in Isaac. | Stock Ray Lance RGB needs a compatible TorchCodec, shared FFmpeg and NPP combination. |
| Experience | Native SO-101 scripted, teacher and exported camera-policy recording, replay, grouped splits, train-only augmentation and separate failure curation. | Desktop-emulated SO-101/G1 input needs a ready CloudXR runtime and end-to-end recording. SO-101 Mimic needs task-space targets and their subtask annotations. |
| Policy | Native ACT updates/resume and action-only inference export, portable chunks and selective reset; visual PPO and frozen-teacher distillation. | SmolVLA lacks a binary-only dependency solution. WAM implementation is deferred. General latent history and measured asynchronous controller execution remain open. |
| SO-101 | Matching six-action Newton state, vision and ACT evaluations. ACT cohorts scored 0/50 placements each. | Six-action Arena scoring, native Mimic comparison, instruction-conditioned SmolVLA and the LeWAM reference. |
| G1 | Pinned 29-body-joint velocity comparison; exported student scored 49/50 falls. Both inference repositories granted access; USD joint names match the published Apple-to-Plate config. | Maintained tracking needs a compatible Lab runtime; G1 manipulation still needs the binary N1.7 server and qualified Arena/controller execution. |
| Evaluation and tutorial | Standalone CartPole capture, local/stock Ray GPU fit, fresh remote headless scoring and separately rendered playback. | Wider qualification of the remaining references, including the native Arena viewer; CartPole does not cover them. |
