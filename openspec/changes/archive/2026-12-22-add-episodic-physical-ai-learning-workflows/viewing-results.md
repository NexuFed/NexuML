# Local and worker viewing qualification

Shared checkout `.venv`, local RTX 4080 SUPER, no separate simulator
interpreter. NexuML `1882d9ed` added evaluation launch options;
`a847da01` exercised them in a browser and `772aa833` covers conflicting
Arena outputs. NexuLibrary `40fcf17` includes the explicit play camera
and the native results in `reports/robotics/so101/curriculum-controls.md`.

## MuJoCo Humanoid playback

The installed `nexulibrary.robotics.mujoco_humanoid.mujoco_humanoid_ppo`
factory ran one CPU batch (`total_frames=2048`, seed 0, 160 optimizer
steps) with a policy export. With the same explicit scenario, both
`play PACKAGE` and `play --trainer-checkpoint CKPT` at `--device cpu
--viewer headless --steps 32 --seed 11000` completed 32 transitions
and one episode. The Gymnasium provider rejected `local`, `webrtc`
and `viser` with `Gymnasium playback only supports headless mode`.

With `MUJOCO_GL=egl`, replacing `--steps 32` with `--episodes 2
--record NEW_DIR --record-frames 12 --record-format both` stopped
capture at tick 12 and playback at tick 36. Verified source hash,
ticks 1–12, increasing capture times and 12 decoded nonuniform 256²
frames in each file, with distinct first and last frames. No locomotion
score inferred. SHA-256:

```text
checkpoint       daceb0e4526bb948c000bfdef57d71a050b74c2c9405645f816c65cbfce8a5c5
pipeline.package f54d09c9e64e85d8cc74330470a4eef8f677bc1cc1ddb027c08a5beb0353b62a
playback.gif     7ce4ffa638559b0a8f9c2ba8df101ff267ee6a2478e50efc48a099b0706c6136
playback.json    1fd7fc2e74281480b92a745642b00a8fd26e05a58c2b998eeea2d5e22a11c9cf
playback.mp4     5860af316e12b85d5febe25e72bd829aef237d3981a7d02972c3b1f448eba449
```

In the shared checkout, `tests/core/test_{policy_playback,isaac_webrtc,isaaclab_definition}.py`
passed 96 tests, including viewer admission, cancellation, selective
reset, bounded recording and cleanup. This does not establish a live
WebRTC connection.

Stock worker `raysubmit_VTQths1ZZr7pvZRe` verified the same package
digest under `13417fe7…`, then repeated the EGL episode-limit command.
Two episodes again ended at 36 transitions. Verified both 12-frame
256² decodes, changing nonuniform RGB, ticks, times and source digest.
Media bytes differed from local. Under `/mnt/data/nexuml-runs/episodic-humanoid-c0179e94e84f4b5eaab461d299cf1098/media/`:

```text
playback.gif  6c75c2fa16f33c43892f63e6ba9d9cde33ffece3ed4d5d69b9e88dbab5eb1cc9
playback.json bd42dda61be894ac9a592ba93c9c592e0f729836758b27252287f5397309d380
playback.mp4  e00bd95a96387ad5b4ac062966130663091faba885f82af59ac538077c382d06
```

## G1 playback

NexuLibrary `997fdae` added teacher-free student selection. With the
pinned hand USD in `NEXUML_G1_USD` and `NEXUML_G1_TEACHER` unset,
set `NEXUML_G1_MODEL=ppo` or `student` to match the package:

```bash
"$P" -m nexuml play "$PACKAGE" --scenario-file "$R/unitree_g1/locomotion/evaluation.py" \
  --device cuda:0 --steps 32 --seed 11000 --viewer viser
```

Both packages completed 32 transitions in both `headless` and `viser`.
Both viewer logs reported `127.0.0.1:8081` and `Server stopped`; a fresh
socket bound the same address afterward. Zero completed episodes, so these
checks do not measure falls. SHA-256 of each `pipeline.package`:

```
PPO     5b78194b92a63dc7d7b7c28da17538723f35bfe71e09fec86de0b1fb3043d2bf
student d8f13ce5dc1bcfe5e8391ffaf60891fb01872b690e6051a04d154920c35d5396
```

For the handless motion reference, use the staged task and environment
variables in NexuLibrary's `configs/robotics/README.md` and run:

```bash
"$P" -m nexuml play "$PACKAGE" --scenario-file "$R/unitree_g1/motion_tracking/evaluation.py" \
  --device cuda:0 --steps 32 --seed 11100 --viewer viser
```

Stock job `raysubmit_5eWigbUH1fe16bnZ` used package SHA-256
`c033e768ca249bf717f95433e96a3c0f49152f09ee67940957e51efb65e00275`
for `headless` and `viser`. Both ended at 32 transitions, two episodes,
and Viser stopped. See [independent tracking scores](acceptance.md#g1-tracking-comparison).

## Separated lift package playback

Ran `nexuml play PACKAGE --scenario-file so101/pick_lift_spaced/evaluation.py
--device cuda:0 --steps 32 --seed 166 --viewer VIEWER` with the matching
`NEXUML_SO101_MODEL` below. All ten Newton MJWarp processes reached 32
transitions, zero episode endings. Each Viser server stopped. With data
selectors unset, `strace -f` of open/openat/openat2 found no opens matching
the lift export roots, frames/videos/meta Lance directories or dataset.hdf5.
DDIM and SmolVLA packages came from checksum-verified archives.
These are playback checks, not success scores.

```text
selector  model                pipeline.package SHA-256
state     PPO                  f7b97467f274c75e90cda11b90cec3e31ce5156fc23ec237cdb717ef2814d93f
state     TD3                  fdd4a6f5f4a7d6cd8e5536a0d7f46fadffa1006f0c8a82ece23058cfdbf717d8
act       208 demos            8722c0934862103fb68a0aea4f4fbf4c1b45570e95515cca15c62763d1780257
diffusion DDIM, 4070 updates   2bc8da0842bdf844aca95b7954b3be75be19a18b243957e3ffe204997ba217f5
smolvla   20000 updates        21f27495b17f2c1d71f79f2305f8327fbfce36f1e900c17a1b5881838cba4eed
```

The qualified privileged PPO teacher also ran from its unchanged seed-17
package `f4248630d81b54c5cab54d6e727779c59476d5c928be0730401f7314016511c7`
on `raysubmit_wpyW3fDsCLLtZGWY`. The same command with `state` and
`--steps 120` completed 120 transitions and three episodes in both modes.
The worker checked the package before each launch and stopped Viser.
The evaluation scenario matched the checkout (`8f3eb8d7…`).

Worker `raysubmit_5hABXSQJfbfAzCK9` moved the training teacher away and
unset `NEXUML_SO101_TEACHER` before running the student with `vision`.
The same package (`dce61be7937bb22574190940455081ee6fad882f60e60ef2257f22fe4eac7f88`)
passed both 32-step runs at 166, zero episodes, Viser stopped. Independent
Arena scoring subsequently measured 0/50. Playback does not imply competence.

## Stack visual PPO and language playback

Lock `13417fe7…`, `cube_stack/evaluation.py`, `--device cuda:0 --steps 32
--seed 166`. Each package ran with `--viewer headless` and `--viewer viser`.
All eight runs reached the step limit with zero completed episodes. All
four loopback servers stopped. These checks do not measure stack success.

Local [SmolVLA packages](smolvla-results.md): used the default front+wrist
layout for fixed-language `9afe76c4…`. Set `NEXUML_SO101_MODEL=smolvla`
and `NEXUML_SO101_ORDER=forward` then `reverse` for the same `e35c5066…`
package. Rechecked both archive targets against SHA-256 receipts.
With training paths unset and offline mode enabled, none of six `strace`
open traces contained dataset HDF5, Parquet, Lance or chunk video reads.

The original `pick_lift/evaluation.py` also played the separated-lift
20,000-update SmolVLA package (`21f27495…`) at seed 166. Both headless
and Viser stopped after 32 transitions, zero episodes. Verified archive
and package digests, no dataset reads in either trace and server shutdown.
This tests the common observation/action layout, not transfer success.

Stock worker `raysubmit_UN6JJMnqipvMU7p6` trained `cube_stack/ppo_vision.py`
from scratch for 4,096 transitions (64 optimizer steps) with a policy
export. `NEXUML_SO101_MODEL=vision` selected its evaluation layout.
Verified all eight exported tensors against the checkpoint, package
digest before both runs and port 8081 reuse.

```text
checkpoint 6978a4583f5b33287512181a78ab6244aa69e33fb82d74d23c65c3f93cf00e18
package    764c3275207b124c4d51213073dd6f83b110ffdfc6a2f4d354f361eaa3116fff
```

## ACT playback variants

Worker `raysubmit_LUWFqfLFnvH3j8qh` checked the historical **stack**
workspace+wrist configuration (24 commands, stride eight). Recorded
166 (success) and 167 (failure), trained 12 steps on 166 only, then moved
the dataset and unset data/run selectors. `NEXUML_SO101_VIEW=workspace`
and `NEXUML_SO101_MODEL=act` selected `cube_stack/evaluation.py`. Both
32-step runs at 166 reached the step limit with zero completed episodes.
Verified all three scenario hashes, checkpoint chunk settings, unchanged
package before each launch, Viser shutdown and loopback 8081 reuse.

```text
checkpoint 24bcd1f2c7090e394593a21a26b5e28f5b1216b6d68a37f38ab914c3f542bb1e
package    09bc6cd0957018c958f2734e69ff85e3bfc30bbfca1de9350cea4bcc01d9c4b7
```

Used the same 32-step command and seed as stack visual playback above,
`NEXUML_SO101_MODEL=act`, and the matching task's `evaluation.py`.
Verified the five separated-lift archives before extracting just `policy/`.
All twelve headless/Viser runs completed 32 transitions without an episode
ending. Six loopback servers stopped. Each package digest matched before
and after both modes. With training paths unset, all twelve open traces
were free of HDF5 dataset, Parquet, Lance and chunk video reads.

```text
pipeline.package SHA-256
stack wrist     302b220fdc34ab303adcedaffa585ba55ecf2f0fb07e698518ee2ad9f7a43002
lift wrist      981a99300e25aedf2b3dabaf4fc44100441fbc623912836479cbd94e3f99a2f7
lift workspace  d8d4b69052bb16d22b717f42d17ebd72f04246c61c818102037e783c30556e68
lift 224²       832df9268e4d95512083e4ce807ef15f8fb3959c852802ce53c97bff2cb19e1e
lift 16/4       e26e1cee2e920f3b04f0fda37a497e3c8bb2a58928813bab81fd4e50027ece75
lift 8/2        8fc153717aaeca2d5b6d816968aae2e35407eff75d5a081957663fabdb5cefe1
```

## Playback boundaries

`play` uses the scenario's playable environment. Arena scores and
recordings remain separate. The G1 Apple hold (`c2338264…`) with
`unitree_g1/pick_place/evaluation.py` rejected both headless and Viser
as unsupported simulated playback. The separated ACT package (`115052d1…`)
rejected local Kit (requires single-agent PhysX state) and WebRTC
(missing explicit private network settings). All four CLI checks failed
before simulation with CUDA hidden. Playback and Isaac definition tests:
82 passed, including unsupported recording. See also the separate
[LeWAM](lewam-results.md#playback) and [Cosmo](cosmo-results.md) checks.

## Live runs

- With both `NEXUML_RUN_SYSTEM_TESTS=1` and
  `NEXUML_RUN_SIMULATOR_TESTS=1`, the prepared Chromium test
  `tests/core/test_isaaclab_integration.py::test_native_spectator_real_browser_train_replay_and_lifecycle`
  passed in 212.46 s. It checked geometry, plots, camera changes, pause
  without stopping execution, disconnect/reconnect, cancellation, failure
  finalization and listener cleanup. Headless and watched training state
  and trajectories matched exactly, as did replay trajectories.
- `train --watch PORT` and `evaluate --watch PORT` are launch options.
  The rank-zero and selection checks are in `test_training_spectator.py`.
  Only `play --viewer viser` with trusted play-purpose settings enables
  that playback viewer. Capture uses the same loopback `--watch PORT`.
- Native Arena headless versus watched: matched PhysX joint reach (0/3),
  Newton pre-grasp (0/1) and Newton front+wrist Diffusion (0/1). Each
  episode lasted 120 steps. These were parity checks, not teacher passes.
  The port was reusable after shutdown. Newton scripted capture at 166
  succeeded in both modes with small numerical and image differences.
  PhysX capture data and episode tables matched byte for byte.
- ACT and Diffusion playback ran for 32 steps headless and in Viser
  on Newton with no training data configured. `play` did not score.
  The camera package rejected combined Kit and Viser, and rejected
  generic evaluation video with an artifact-capable logger. These
  negative tests do not establish Kit display or Newton recording support.

The separate prepared-worker public CLI browser test stopped at its
storage preflight locally: `/tmp/ray` is overlay here, not the required
ext4 mount. The unchanged fixture passed on a stock GPU worker with
ext4 `/tmp/ray` (`raysubmit_LY7YzHJ8P62RUkzF`, lock `13417fe7…`).
Ran `physical_ai_native_setup.py` before `physical_ai_browser_setup.py`.
After an archive URL returned 404, supplied the 27 digest-checked Debian
archives via `NEXUML_BROWSER_DEB_CACHE`. `physical_ai_cli_viewer.py`
validated the exact eight JUnit cases with no skips (359.35 s). These
cover Chromium CLI train/replay lifecycle, isolated sensor trajectories,
partial startup failures and owned cleanup. The receipt marks the broader
visual/private-route review unverified. No Kit display or WebRTC claim.

Worker directory `/mnt/data/nexuml-runs/episodic-viewer-bfe8b1936e394264a1f9795b705ebdd4`:

```text
browser-setup.json       86f860ea893a64986db5367d7dc7c7907de649b037150049663f0396bd11b6b9
native-viewer-junit.xml  39d8ed7379cb345e6a73c41ca964a8bfbf7288132dd3277afaed30c035c5cc04
receipt.json             c775e11f5d742b10cbba01692ec9704b44e2555042561f2d9e0041356542b332
```

## Staged manipulation playback

Rechecked all nine 4,096-frame curriculum smoke checkpoints below.
Both modes finished 32 transitions at seed 166 for each checkpoint;
all nine Viser servers stopped. Used `--trainer-checkpoint` and the
matching `evaluation.py`, except `multi_object/sequence_evaluation.py`
for continuous sequencing. Selected `NEXUML_SO101_MODEL=vision` for visual
PPO and `NEXUML_SO101_VIEW=asymmetric` for stack TD3/SAC.

```text
checkpoint SHA-256
cube_stack-ppo_vision 643a4bb11a0c7bfcb41ea029d354ff4223341fb7662618594dbdc968ff2aacd8
cube_stack-sac f78d944f35a17534c8e63654c31b35364157201f83d70516d061c31b332cdb61
cube_stack-td3 5a071cd4423a731e4b6da033d4665dcf24a0657dd66dd91b50e9146c4d261d1c
multi_object-ppo 64973455847c1ad9d80340e00e404a3b28f34636b19fdea50a08de86e1a3eeba
object_reach-ppo_vision e1300024459c0c291f9464ba706b227cac1265feafacc176983afb84fde389d3
pick_lift-td3 e691efd0303cf84a371c7e3100a5fa6cddae4c1715da5dbb1883d6586e3c7b6e
pick_lift_spaced-ppo d27643621b86dd17219d80d7071e8a9aff0f47876cd341252f48cac687fa268b
pick_place-td3 4e2960ba5f0504a438ecaf369af8a26daed689124af0d721b6088084d51d87e7
pick_place_tray-ppo 090d00eee55432cafa94f96ac94fa956ef7f9c780d71cd6033f3eae5c022fc1c
```

Six additional `cube_stack` smoke fits used 4,096 CUDA frames each:
asymmetric PPO, binary warmstart, visual distillation from the smoke PPO
and continuous stack, push and pick-place. Checked checkpoint counters
(64 optimizer steps each except one for distillation) and exported actor
tensors. All twelve package runs reached 32 transitions, zero endings
at seed 166 on Newton MJWarp `cuda:0`, headless and Viser. All six
servers stopped. Student playback had the teacher variable unset.
The continuous runs used a temporary play camera; NexuLibrary `3f96140`
exposes the goal selector and play camera in `ppo_mixed.py`. These are
playback checks, not successful-teacher evidence.

```text
pipeline.package SHA-256
ppo          e7fd069603bd39f3cb29fa87b3a467ff34ed4df887ea349997e2fa10cb1aaf42
warmstart    1d8e57b099841a8f187c062482c57a1a972d4245ba67a2405cb382ff43592180
distillation d6c7adffcf5c175c695c2dd510c2369d41ba331bc08f2894bfb0c3881c25c4b0
stack        fe70da033a411fdfdbcc08d8055f4af75ff1c79577ec63e6886dd28d1126f7e6
push         3cf00e5962221aec8be4a5033c346b8c3dc63bb7185f3920ae4bf11e499b7104
pick-place   c753077cc20b244be97df414efda512265579d8a61ff5e7c5368968340481026
```

NexuLibrary `375c0ec`, NexuML `a35eb918`. Used `nexuml play PACKAGE
--scenario-file so101/pick_lift/evaluation.py --device cuda:0 --steps 32
--seed 166` headless and with `--viewer viser`. Selected
`NEXUML_SO101_MODEL=act` for ACT and `lewam` for the tiny and native
[lift exports](lewam-results.md#picklift-capacity-comparison). All six
Newton runs completed 32 transitions, reaching the step limit before
episode completion. All three Viser servers stopped. No task score.

State PPO, NexuML `a4773484`, NexuLibrary `8335f5c` (reach) and
`1a88e6a` (placement and lift). Ran each stage twice at seed 166:

```bash
.venv/bin/python -I -m nexuml play --trainer-checkpoint "$CHECKPOINT" \
  --scenario-file "../NexuLibrary/configs/robotics/so101/$STAGE/evaluation.py" \
  --device cuda:0 --steps 32 --seed 166 --viewer "$VIEW"
```

Both `headless` and `viser` reached 32 transitions per stage without a
completed episode. Each Viser server stopped on loopback port 8081.
The original lift checkpoint rejected the changed task module after the
camera factory was added. Kept the identity guard and trained a fresh
4,096-frame checkpoint with `pick_lift/ppo.py -O training.total_frames=4096`.
Separately, with NexuLibrary `ef18e08` source and its matching evaluation
scenario, the original lift checkpoint completed 32 headless transitions
at the same seed. No checkpoint metadata was edited.

```text
Trainer checkpoint SHA-256
end_effector_reach b0fd8ba19a304700cd743442fec960a4d484a609cf0454fbce64e982c8caaa3a
object_reach       702e7073a4eecd893c99ea8ff3cd2be76ebce6cfd38e216298718c4d0c5f4199
pick_lift          85988492b375897c2fe5fc1beac6280d36314a0c596e8cd7655b91d9cb8de336
pick_lift original af9cf59666e0607eacc5e0341faf4761c74d7f3c0b9d5c82fee74fe20b2e3203
pick_place         c91693976b2312e94fa01fbebbfd655b1c60f4e23dd042c5afc47797a6bdf56a
```

## Public CartPole tutorial

NexuML `a4773484`, NexuMLTutorial `37938e8` examples, commands in
`78a90cc` tutorial 10. Local shared environment, one CUDA device.
Collection with and without Kit launch variables produced identical RGB,
state, action and timestamp arrays for all six 16-frame sweeps. Converted
the first recording to standard LeRobot and Lance. All 64 two-command
training windows matched exactly; frame 15 mask `[False, True]`.

Two epochs gave 16 updates and test action MSE 1.065914. Preserved the
first export, resumed with the explicit scenario and `-O training.max_epochs=3`.
Every optimizer slot advanced to 24 and both weights and biases of both
linear layers changed. Test MSE 1.023915. Step 16 headless and watched
evaluation matched (mean return 0.05427443); step 24 watched returned
0.05439246. Each ran two native four-tick truncations, no evaluator limit.
These are execution checks, not evidence of balance.

Without Kit settings, step 24 checkpoint headless and package Viser
playback each ran 32 steps, eight episodes, seed 11000. Loopback servers
on 18371 (evaluation) and 8080 (play) stopped. Step 16 checkpoint playback
with `--record DIR --record-frames 12` rejected Newton before recording:
Isaac playback media requires headless single-environment Kit PhysX.

```text
SHA-256
first HDF5  a95f415aa409c7c3f06257d9be2d49f6c87747af38e8f8ead0345a9f9aac1b57
step 16 ckpt b0ceaddf66dab4b4078d6ad62f756c5869e24df214a87433e1ff63cefc99515d
step 16 pkg  6a7d2289b10281180d90f3965bf91637c4b8a6f73a358f2f8291dcfb280287ca
step 24 ckpt 752b6a5115c787e7bcc699dac91f443353252f25c7a4643495e59fe105cecf66
step 24 pkg  1135dcc0f2ddf7f84692da99833561fe1b490f04e6d642059583f234a762c775
```

## Worker playback: joint reach and continuous gripper

Stock GPU job `raysubmit_dXsLpCxsa9ymy7f6` used the explicit
`joint_reach/evaluation.py` from NexuLibrary `d09e92a` with Kit PhysX.
Each checkpoint (seed 166) and the imitation package (seed 10000) ran
32 transitions in both Viser and headless modes. Completed episodes
matched by mode: PPO 3, TD3 0, SAC 0, imitation 3. All four loopback
servers stopped. The play-only viewer preserves the three Arena goals.

`raysubmit_QmuvMTwUvrvixRMr` used `ppo_mixed.py` from `3f96140` with
the same goal at fit and play. Each 4,096-frame smoke fit produced one
package for both modes. All six runs reached 32 transitions at seed 166
without episode completion. All three Viser servers stopped. These
are playback checks, not success scores.

```text
ppo.ckpt    4e795e15d85faaccff6d653c178a6c28a5fa311ffe5d48761722e92841f14021
td3.ckpt    9c1b0edb9117d60cfb933aaaddfebc8a1622fa6821ddbce788a6608d79609852
sac.ckpt    d59e3573ad67cc08481cfb16bac03626d3372a69a9783c77b300c123408a70c0
imitation   bdd5f1fa476178be68cb801c4d2e53c61643a363b47a444a0fe327d8e10801ec
stack       2976895a22e444432f3fdb828e42af458aa14de8f59f4f104e66c4618ce37d08
push        f00c4374a88bf3a8798005b9a37603182a6a08ed4c8592e003e5766722f69bf3
pick-place  eaac5e694f53d822606dd88cd4ad472d3877fa57b5e747c8e00b02b48302cf84
```

## Bounded joint-reach media

Local Kit PhysX, one environment. Ran `play --trainer-checkpoint CKPT`
or `play PACKAGE` with `--viewer headless --device cuda:0 --steps 32
--seed SEED --record DIR --record-frames 12 --record-format both`.
PPO and TD3 checkpoints at 166 and the 500-update imitation package at
10000 reached 32 transitions (3, 0 and 3 episodes). Each manifest matched
its input bytes, ticks 1–12, increasing capture timestamps and `capture_limit`.
`ffprobe -count_frames` decoded all six GIF/MP4 files at 256×192, 12 frames
each. Separate two-update imitation playback failed the action lower bound
at 166 and 10000. No clipping or successful recording claimed for that model.

```
PPO     4e795e15d85faaccff6d653c178a6c28a5fa311ffe5d48761722e92841f14021
TD3     9c1b0edb9117d60cfb933aaaddfebc8a1622fa6821ddbce788a6608d79609852
fit-500 bdd5f1fa476178be68cb801c4d2e53c61643a363b47a444a0fe327d8e10801ec
fit-2   7b37d86ddea34b2a1f9cd36044f15b27a604c9fd7f32ab7f951d81cf74df7c0d
```

Stock RTX 4000 Ada worker `raysubmit_XVRMKMx1AGMiJXMf` replayed the same
`fit-500` package at seed 166 under lock `13417fe7…`. After the per-job
sync, run `tests/fixtures/physical_ai_native_setup.py` with the job's
Python and prepend `$UV_PROJECT_ENVIRONMENT/native-runtime/usr/lib/x86_64-linux-gnu`
to `LD_LIBRARY_PATH` before applying the Kit USD/plugin launch settings.
Kit already shipped `libvulkan.so.1.4.313`. No driver or image change.
Playback reached 32 steps, three episodes. Verified package digest,
increasing timestamps, native ticks 1–12, `capture_limit` and both
12-frame 256×192 decodes with PyAV.

`/mnt/data/nexuml-runs/episodic-media-1fd4037302354e77aaf335a757aa5644/media/`:

```text
playback.gif  f8f903e7416d374dba6af3d48860f5aeb1c4965eea7b61d0d2dd5a13ff7124e7
playback.json e1dea239a408e5763ffaf73a85a2b1fc21656a6ba41f02026aea6690c8f8448e
playback.mp4  1147e8e2e0692fca0f960758674790ed0749633540e7fb3d53958a84e63cddab
```

## Independent offline snapshots

Set `training.snapshot_every_n_steps` on a complete offline policy and
select `policy_evaluation.process` or `policy_evaluation.ray`. See
`docs/src/content/docs/how-to/lerobot-data.mdx` for the CLI example.
The rank-zero learner exports an inference-only package. The existing
worker verifies its digest and returns source counters; physical frames
are null for offline training. Only a local process snapshot accepts
`train --watch`. Ray uses the connected runtime and reserved resources.
No evaluation video or additional learner is requested.

Used NexuLibrary `40fcf17`, two Lance episodes (162/166) and bounded
Newton evaluation at 166. Each worker ran separately from the learner.

- CLI ACT: three optimizer steps, watched process evaluation of step 2
  for eight ticks. ACT CPU learner with a blocking local Ray snapshot:
  three updates, one CPU and one GPU assigned to the evaluator, eight
  ticks, digest `5b4c12ed27d93ad79207fdef535f1c37ead18da8282c6b87c1346ab56f0f264c`.
- CUDA Diffusion: four updates. Step 2 ran for 12 ticks; step 4 was
  skipped while busy. Fit drained exactly one result, digest
  `70fa6c810dc36e58e7f88e501f2a7be4b64567ef1d453be48e02289ff42daf7f`.
  The worker reported `127.0.0.1:18371`; the port was reusable after fit.
- The Ray ACT and process Diffusion probes checked that the learner did
  not import `isaaclab`. Both hit the requested evaluation limit without
  task success. This qualifies scheduling, not grasp quality. Unpublished
  WAM dependencies and unqualified pretrained assets prevent full VLA/WAM
  runs. An autoencoder or other training-only stage cannot supply a policy.
## Merge-readiness compatibility checks

The locked Lab, Sim and Arena versions are recorded as runtime provenance.
Shared Arena setup imports the native experiment support it needs; individual
tasks provide their own dependencies and control mappings. Version strings
and cuRobo package presence are not shared admission checks.

The spectator still checks the exact upstream implementations it relies on:
Isaac scene providers and managers for display-only reads, the Newton/Viser
viewer for local geometry and lifecycle, and Viser's HTTP/WebSocket server and
frontend startup for binding and cleanup. A changed implementation needs review
before enabling the spectator. The bundled frontend, explicit loopback bind,
disabled sharing and cleanup on construction failure remain required. These
checks do not constrain headless scoring.

The first NexuCluster readiness worker connected and reconnected using
Chromium software WebGL over loopback `kubectl port-forward`. The browser
received 228 and 246 updates after connecting and reconnecting, respectively.
The simulator logged 154 complete episodes in 1,700 paced control ticks.
Viser shut down and the bind test recovered the worker port. The enclosing
75-second timeout returned 124 despite the completed playback receipt.
This tests the private route from the engineering host; the laptop check is
still open.
