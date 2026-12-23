# LeWAM port and staged training probe

NexuML `da715d89`, NexuLibrary `7271b8c` (stage restore) and `021fecc`
(forecast diagnostics). Same workspace Python and lock as the [baseline](baseline.md),
LeRobot 0.7.1, RTX 4080 SUPER. Training used local sources for the three
[patches](patches/) against `lukehollis/lerobot-lewam` at
`5639900ea73b9fd4c684eb7dd84c9af23bf3be5d`. The baseline records the 85
upstream tests. No site-packages edits. This verifies the patch, not
installation from a published revision or worker reproducibility.

## Pick/lift capacity comparison

NexuML `4c5eff0a`, NexuLibrary `ef18e08` and `75b596f`. The installed
`so101/pick_lift/collect.py` recorded the scripted controller against
the sustained lift predicate. Seed 1000 (train) and 9000 (validation,
stored as test) ended successfully after 63 and 67 commands. Initial red
cube XY positions were (0.297, −0.074) and (0.161, 0.070) m. Minimum
heights over the final ten states were 73.39 and 72.41 mm. Native
curriculum tests passed 11/11. Standard LeRobot and Lance returned
identical metadata, observations, actions and masks for all 130 windows.
Both lift stages rejected the stack dataset.

Following the sibling robotics README with `NEXUML_SO101_LEWAM_CAPACITY`
set to `tiny` then `native`, fitted `lewam_vae.py` on Lance, calibrated
on CUDA in a fresh process, then fitted `lewam_world.py`. Each used
`NexuSession.fit()` with one epoch then resumed to two, batch 8, seed 7.
Both calibrations visited exactly 63 unique train frames (126 images),
sequence digest `ecfcd0fed8d9dd824c1492aada42c79d1df4e2dd8d7c64a8f0841f0b1c30e46f`.
For the native VAE, independently recomputed CPU posterior-mean statistics
with the upstream resize, encoder and Welford accumulator on each video
backend. Count (18,144 per channel), mean, M2, sample variance and
standard deviation matched exactly across the two train streams.
Native rejected a tiny calibration on the same stack dataset. The
previous stack checkpoint still restored with width 96.

| Capacity | Stage | Validation objective, steps 8 → 16 | Peak allocated CUDA bytes | Restored tensors | Optimizer entries at 16 |
|---|---|---:|---:|---:|---:|
| Tiny (48², width 96, depth 2) | VAE | 0.584252 → 0.560335 | 336775680 | 278 | 112 |
| Tiny | Joint | 1.716932 → 1.610150 | 61376512 | 280 | 79 |
| Native (96², width 384, depth 8) | VAE | 0.576960 → 0.538159 | 3165729280 | 438 | 112 |
| Native | Joint | 1.683191 → 1.528632 | 839972864 | 440 | 159 |

Final stage tensors matched exactly, scheduler epoch 2, CPU/CUDA RNG
saved. With CUDA initialized as at training start, the RNG callback
restored both streams byte-for-byte after reseeding for all four final
checkpoints. A standalone probe before CUDA initialization failed this
check. EMA changed and the frozen autoencoder stayed identical across
joint continuation. Both isolated CPU packages retained the lift task
and matched checkpoint actions bitwise over seven seeded ticks, two
lanes, resetting lane zero after three ticks (final cursors 4 and 3).
One validation episode and different image resolutions do not establish
better control or forecasting.

The matching front+wrist ACT baseline (`1067fb6`) read all 130 Lance
windows, including seven padded targets at both terminal frames, and
rejected the stack pair. Ran `nexuml train --scenario-file
so101/pick_lift/act.py -O training.accelerator=cpu` from the robotics
scenario directory with the shared interpreter. Two epochs, 16 updates,
validation ACT loss 5.477392. This objective differs from both WAM losses.

```text
SHA-256
1000 HDF5     20af1f9109eeff21f8917c3e4e107cd3b008d7e7799188ef7dd857f3ba8fdb0b
9000 HDF5     515643e9d840b54eaab769b4e8b32b681336f8c294230306d828cd130d585b72
tiny VAE      684dbb6a15b8509699d63dc832230943acb032a0b4adf387a2c69c748f8c9c81
tiny joint    9b9243c57e5391e80e71857c88a812b059ee09e876cb6125ba397442bd4ad187
tiny package  0a4d2bcd525253a039a89999c4ff601f102863c0ceef58c88eb7f4568e1eca47
native VAE    9481b0a7014c64a9a0593d16eda8d64193a3bbebe44ec43093e1fd4ca86de93a
native joint  afb414547d3674c9a986e08c197e5f36d468aef711661a5c0a663123d64a6ece
native package af57b2b9ea0fd224829189460692684094e09ea806c5e44e09f1105fcce00eaa
lift ACT      f76f740843172c8bcebbd1a5432eff6befce599b2bce40194f8c5e1adcd15b01
ACT package   55a474526609ada218e2ad1a4ace8e6ca932431d1b7dfa591b7e59a9f84fa8e4
```

### Independent lift control

On NexuML `6f99b757` with NexuLibrary `1a88e6a`, ran each package above
with `NEXUML_SO101_MODEL=act` or `lewam` and `nexuml evaluate PACKAGE
--scenario-file so101/pick_lift/evaluation.py --device cuda:0`. All three
failed all 50 Newton Arena starts (10000–10049), Wilson 95% 0–7.13%
each, mean length 120 ticks. These are original v1 starts, not the
separated v2 revision. One training demonstration and 16 policy updates
did not establish control or a capacity advantage.

| Policy | Rollout s | Ticks/s | Decoded action p50/p95/p99 ms | Peak Torch CUDA bytes |
|---|---:|---:|---|---:|
| ACT | 72.377 | 82.90 | 0.274 / 4.637 / 5.189 | 1,221,866,496 |
| Tiny joint | 88.938 | 67.46 | 1.008 / 12.311 / 13.004 | 20,097,536 |
| Native joint | 105.517 | 56.86 | 1.018 / 23.135 / 24.049 | 536,952,320 |

## Calibration and continuation

Used the two successful stack recordings (162 train, 166 test), H.264
96×96 front and wrist, 20 Hz. In the cube_stack scenarios, trained
`lewam_vae.py` on Lance for one epoch then resumed with two total epochs.
Ran its native calibration command twice in separate CUDA processes.
Both produced identical latent statistics on explicit episode 0, excluding
episode 1: 96 distinct base frames, 192 camera images, center-square 48×48,
no augmentation, 6,912 values per latent channel.

Separately, on CPU, used the same VAE and native processors with (a) a
temporary image-backed LeRobot reference containing the decoded train
pixels, (b) standard LeRobot video and (c) Lance video. Required exact
equality of count, mean, M2, sample variance and standard deviation. All
three passed, including frame sequence SHA-256
`eb196dfcc0433305675768017bf4d560237161b087844f1d4022ee52e29ce225`.
This compares identical decoded pixels, not lossy video against original
renders. Zeroing M2 in memory triggered native degenerate-channel rejection.
Wrong count, near-zero M2, NaN and infinity were rejected too. Independent
scratch copies rejected altered config and weight bytes, a different
dataset root and a swapped training split. Calibration refused a world
checkpoint; policy export refused a VAE checkpoint.

Used the first CUDA calibration for both `lewam_world.py` and
`lewam_action_only.py`. All three stages used renamed experiments, seed 7,
batch 8, 12 → 24 optimizer steps, scheduler epoch 1 → 2, saved CPU and CUDA
RNG state and changed weights. Each continuation used its full trainer
checkpoint. Restoring the resulting stages reproduced all 278 VAE-stage
and 280 tensors per world-stage checkpoint exactly, including stage-specific
buffers. Joint and action-only runs changed 154 and 148 state entries
respectively, including EMA; frozen VAE tensors stayed identical. Test
objectives were 1.740588 → 1.723723 and 1.012000 → 0.964089 respectively;
these losses cover different targets. Replacing the final three padded
actions in a test window with 10,000 left seeded joint loss exactly unchanged.
No Isaac import during fitting. Native CUDA calibration and fitting in one
process conflict over TF32 settings; use separate commands.

Both inference packages reloaded in a fresh isolated interpreter without
the patched source directory. First actions for two zero observations
matched checkpoint inference exactly (seed 7). The joint package also
matched latents and decoded RGB for two constant 0.25 histories and zero
actions (seed 19). Selectively resetting lane 0 restored its complete
initial state and preserved lane 1, cursors `[4, 1]`.

## Native stack continuation

After the lift comparison, repeated the stack sequence on NexuML
`edc900c7`, installed NexuLibrary `1067fb6` and the patched LeWAM source
above. Same 162/166 Lance recordings, seed 7, batch 8, 12→24 steps per
stage, `NEXUML_SO101_LEWAM_CAPACITY=native`. VAE test loss fell from
0.567535 to 0.488559; joint test loss from 1.641548 to 1.493650 versus
1.740588 to 1.723723 for tiny. Native has 58,088,943 total parameters
versus 1,831,167 tiny, including frozen weights. Peak Torch CUDA
allocation was 3,165,729,280 bytes (VAE) and 839,972,864 (joint).
These are short functional comparisons, not evidence of policy quality.

CUDA calibration visited 96 train frames. On CPU the two video backends
matched exactly on count (27,648 per channel), mean, M2, variance and
standard deviation. Full continuation changed 115 VAE-stage entries and
318 joint-stage entries including EMA, with frozen VAE unchanged. All
438/440 stage tensors matched after restore, all 112/159 optimizer
entries reached step 24, scheduler epoch 2. Both callbacks restored
CPU and initialized CUDA streams after reseeding. An isolated two-thread
CPU interpreter without either source path reproduced seven checkpoint
actions per lane exactly after resetting only lane zero at tick three
(cursors 4 and 3). No simulator imports. The stack Arena results below
belong to tiny.

```text
SHA-256
VAE 12     8657cc3cb44a0716aeea27d5b6b5b1b316b03b7b08e2e4b3810f068c7538677a
VAE 24     709abbea918daa274b3c300d4e0bc853d0360651dedb36b2247ddb8709a74571
joint 12   0a6b794dbe673e0fb83dde9d6323365b11f7930c5c69859074a25e549e20980c
joint 24   6a5432fe76b0c7e4675e7cf673b648be9afb11dc0c693f352fd07a8b2dd89cdc
package    fd796c06316d08465f8b86b10d124fd06ae2988997d91b7a8cd7285df6cc5687
```

### Native forecast checks

Ran the CPU forecast command below on both native joint checkpoints,
seed 7, three threads. Each split has one test trajectory. Across 107
stack and 58 lift windows, copy-last beat the conditional forecast in
all 660 camera/horizon comparisons. Ignoring or shuffling commands gave
the same mean errors to seven decimal places. These are overlapping
windows, not independent trials.

| Task | Camera | Conditional RGB MSE, 350 / 400 ms | Copy last, 350 / 400 ms |
|---|---|---:|---:|
| Stack | Front | 0.202228 / 0.204245 | 0.001444 / 0.001569 |
| Stack | Wrist | 0.188092 / 0.187729 | 0.002214 / 0.002313 |
| Lift | Front | 0.208630 / 0.209036 | 0.001876 / 0.002002 |
| Lift | Wrist | 0.219090 / 0.219570 | 0.024802 / 0.025337 |

Rescored the same restored stack trace described below with native
weights and two threads. Maximum absolute differences from the recorded
branch were 5.36e-7 RGB and 1.91e-6 latent. Copy-last won all 16
comparisons on each metric. Increased capacity did not establish
useful action dependence at this budget.

```text
SHA-256
stack forecast   b77c6e784f2cf1de63efb0d76f1b35c6709840bd308a2b18146cb339ec5a6e7a
lift forecast    21243463aa76f4e9075fe14ce8f82e0145e92ea25facfce19a922d94c7f7a1b1
stack branches   7e5568c5c6607616d5efbfc722bdaa849f117c20af4f1db7c6fa8f918c18c1fa
```

## Predictive quality

`python -m nexulibrary.robotics.evaluation.forecast world2.ckpt forecast.json`
on the tiny stack checkpoint, CPU, seed 7. The 107 complete overlapping windows of episode 1 are one
trajectory. Conditional and action-marginalized samples used identical
world noise. `--watch 18383` rendered a loopback Viser diagnostic panel,
released the port and produced byte-identical JSON (428 rows).

| Camera | Horizon | Conditional RGB MSE | Ignore actions | Copy last |
|---|---:|---:|---:|---:|
| Front | 350 ms | 0.158364 | 0.158364 | 0.000486 |
| Front | 400 ms | 0.157043 | 0.157043 | 0.000560 |
| Wrist | 350 ms | 0.208137 | 0.208137 | 0.001945 |
| Wrist | 400 ms | 0.208220 | 0.208220 | 0.002039 |

Failed predictive quality: copying the last frame wins throughout. No
useful action dependence demonstrated. LeWAM supplies measured joint offsets
and predicted commands in the panel, not predicted joint trajectories.

NexuLibrary `f383dcc` added a seed-7 within-window permutation of whole
commands using a separate generator. All 107 windows changed (maximum
absolute command change per window 0.000391–2.0). Shuffled RGB MSE equaled
conditional MSE exactly on all 428 rows. The original metrics reproduced
exactly.

## Separated lift: matched native objectives

NexuLibrary protocol `2e51b60`, scenario `7deaa6d`, local patched
sources only. Verified identical data configuration on all four world
checkpoints: 54 successful training recordings, eight validation recordings,
96² front+wrist, seed 17, batch eight, LR 0.0001. Native VAE 407→814
updates, validation loss .05604→.03482, peak Torch CUDA 3,165,729,280
bytes. Both objectives loaded the same calibrated weights strictly.
Calibration used 3,252 training frames, no validation frames.

| Objective | Validation loss 814 → 4,070 | Fit seconds first + resumed | Peak Torch CUDA bytes | Adam entries |
|---|---|---|---:|---:|
| Joint | .23271 → .11043 | 48.0 + 242.4 | 842,856,448 | 159 |
| Action-only | .10781 → .04018 | 58.8 + 209.9 | 839,450,624 | 156 |

Losses differ in objective and are not directly comparable. Verified
finite optimizer moments and counters at both budgets, saved RNG, frozen
calibrated autoencoder, changed denoiser and corresponding EMA tensors.
After moving the shared G1 joint order out of the Arena evaluator
(`711a1a8`), retried action-only export from the completed checkpoint.
Both isolated CPU reloads matched seven steps exactly, including one
lane reset (final cursors 4, 3).

On 9000–9049 both scored **0/50** (Wilson 0–7.13%), paired difference
0 points [0, 0]. Joint reached nine approaches and eight grasp proxies;
action-only eight each. Neither lifted. Verified all 12,000 failure ticks.
Joint/action-only p95 action 24.67/22.40 ms, p99 72.37/23.42 ms,
50.14/56.62 ticks/s, peak Torch CUDA 536,953,344 bytes each.

Joint forecast, seed 17, ten inference steps, same world noise across
controls. For each of 395 complete windows score both cameras and two
horizons, then average windows within each episode and weight episodes
equally. Lower RGB MSE is better.

| Camera, seconds | Conditional | Copy last | Shuffled | Ignored |
|---|---:|---:|---:|---:|
| Front .35 | .314451 | .001819 | .314452 | .314437 |
| Front .40 | .317226 | .001968 | .317227 | .317202 |
| Wrist .35 | .158673 | .024745 | .158673 | .158718 |
| Wrist .40 | .154395 | .025534 | .154395 | .154511 |

Conditional beat copy-last on 26/1,580 individual comparisons but 0/32
episode-camera-horizon means. It beat shuffled on 21/32 and ignored on
18/32. The matched screen fails both control and forecast requirements.
Stop scaling; 9.3 remains open and 9.4 remains conditional.

```text
SHA-256
VAE 407             60dd74ea411596a2280d0919465f2bbcbdccde7132d14abeff23043f6689c347
VAE 814             909ecfb4b316aa8bae068df8a59beb68bedf33f9ec49aaf7b1ec7bc85a2f8680
calibrated weights  558e759c9ef7d5d7c5da93bbb4ce5aeefe3c4bf008ffc60f055983e5b24cfc83
joint 814           4047fdbe630babbb96e8c120b7ecf685c2537cf3a33d9a9dadd1afb5c4b4bd1b
joint 4070          45848521283712607ca065c18db16d6d9136e64b64624b80cc64e080d10327bb
joint package       736c81878fde41584ac19e82a22bcb2ae44dc72695b0ce4fe7622ff72500cd23
joint report        ce9f4f14f25ec7eab8000069139a6e185d66926731d7e0231a0702b16a8f499d
action-only 814     23079df552924f4ee44fed0a41283a8bc8a6363c89744715d5f0e2d0446d2157
action-only 4070    e8f78bcfc05355e732b3a029c77622704aef6c3618306581b67ab41530849eca
action-only package 179fcb97ecb2397b9145a73e1cb4e0189466b7aca9803d88eb14dc3b4bbc79df
action-only report  deb0512f6e184671c72fa1121142a0e8dc72d0a7b87fd563ae7c4bae76217206
forecast.json       521e93e04e5932a98d475857ee2a2c16de510ed16c9908606d86b7df0ed41fad
NexuLibrary reports/robotics/so101/
lewam-lift-control.jsonl 45639057f5956ecb9c10b194b4ecb3c1580dfc54c9c789c4374c8c4eee5892e6
lewam-lift-errors.jsonl  405f1fffe7e158c9e5805079cd987589d1a88c894336a01ac2ca81c237b3ae3c
```

## Restored-state counterfactuals

### Separated lift, native joint model at 4,070 updates

NexuLibrary `reports/robotics/so101/lewam-lift-branches.jsonl` SHA-256
`6efcc0ecb7ceb3106b800c06c4469672249fb9487cd4aa476fc51db6347956f4`.
Use the replay and score commands below with `--spaced-lift --episode-index N`
on replay and `joint/world10.ckpt` on score. For validation recordings
9100–9107 use N=0…7 and frames 39, 37, 42, 43, 43, 50, 39, 41
(first close +13). Restored the same pre-command state for each branch;
verified capture, checkpoint and trace hashes, initial cube positions,
recorded commands, joint trajectories and decoded RGB copy errors.

| Branch | Final cube height range mm | Mean copy-position error mm, 350 / 400 ms | Mean copy-joint RMSE rad, 350 / 400 ms |
|---|---:|---:|---:|
| Recorded | 61.7–103.2 | 53.39 / 65.29 | .232 / .255 |
| Open | 19.4–27.5 | 16.22 / 16.33 | .458 / .530 |
| Push | 22.1–28.2 | 37.12 / 43.75 | .111 / .123 |
| Hold | 21.9–27.8 | 17.19 / 17.18 | .084 / .086 |

These are eight matched starts, not 32 independent trials. No branch
completed the sustained task during its eight ticks. With identical noise,
the largest absolute RGB prediction changes versus recorded were .176
(open), .106 (push) and .115 (hold). Conditional RGB beat ignored commands
in 72/128 camera-horizon comparisons and shuffled commands in 51/128.
Shuffling a constant hold changes nothing. **Neither RGB nor latent
predictions beat copying in any of 128 comparisons.** Sensitivity to
commands did not yield useful forecasts.

### Paired RGB error on the eight lift starts

The [paired report](https://github.com/NexuFed/NexuLibrary/blob/a752da5c1fb21cb44e550b5db5b74a143e2dd0fb/reports/robotics/so101/lewam-lift-rgb-paired.json)
uses the original validation recordings above. Reproduce it from the
NexuLibrary root without a simulator or checkpoint reload.

```bash
python tests/robotics/benchmarks/so101_counterfactual.py compare-rgb \
  reports/robotics/so101/lewam-lift-branches.jsonl paired.json
```

Average the four interventions within each parent, then resample the
eight parents together across all controls, cameras and horizons
(10,000 draws, RNG 73). Positive differences favor the conditional model.

| Camera | Horizon | Copy-last minus conditional RGB MSE | Paired 95% interval |
|---|---:|---:|---:|
| Front | 350 ms | −0.31339 | [−0.31433, −0.31234] |
| Front | 400 ms | −0.35220 | [−0.35267, −0.35168] |
| Wrist | 350 ms | −0.20272 | [−0.20438, −0.20126] |
| Wrist | 400 ms | −0.15146 | [−0.15418, −0.14811] |

Copy-last wins in every cell. All four shuffled-command intervals
include zero. This reanalysis supplies no new parents or displacement
estimates. D9 still requires independent forecast and closed-loop tests.

### Historical stack

NexuLibrary `c5c93d2`, `reports/robotics/so101/lewam-counterfactual.json`
(SHA-256 `875af99e57dd488dc392c9b3f4b91f419ec585a05b97e60ddc92bd03ae5869d8`).
From NexuLibrary with the shared Python, patched LeWAM available for scoring,
and `CAPTURE` pointing at the scripted seed-166 test HDF5:

```bash
B=tests/robotics/benchmarks/so101_counterfactual.py
python "$B" replay "$CAPTURE" 49 branches.pt
python "$B" score world2.ckpt branches.pt counterfactual.json
```

Restored frame 49 before the first command of each branch. The ten recorded
scene tensors (robot and three cubes, including velocities) matched exactly.
Current front/wrist images and joint offsets matched within 1e-6 absolute.
Scoring checked the test seed and reset group; a changed group was rejected.
No training variants were generated. Parent capture, trace and checkpoint
hashes, commands, native stack flags and trajectories are in the report.

| Eight 20 Hz commands | Cube displacement at 350 / 400 ms | Final height |
|---|---:|---:|
| Recorded closed-gripper lift | 67.5 / 75.8 mm | 95.8 mm |
| Same arm, open gripper | 8.3 / 7.7 mm | 20.4 mm |
| Lateral push | 44.2 / 54.4 mm | 22.9 mm |
| Hold first command | 4.1 / 4.6 mm | 20.8 mm |

No branch completed a stack within eight ticks. With identical context and
world noise, **predicted RGB and latents were bitwise identical across all
four branches**, despite different actual outcomes. Copy-last beat
conditional predictions on both metrics in all 16 camera/horizon/branch
comparisons; shuffled and ignored commands matched conditional errors.
Joint and cube trajectories have copy-state errors only: this model has
no future joint or object pose head. This is one diagnostic start, not a
forecast quality pass or a pretrained Cosmo result.

### Why identical predictions?

Repeated those four branches on CPU, seed 7, instrumenting the first world
noise prediction and toggling only `use_ema` and `clip_sample` in memory.
Values are maximum absolute changes from the recorded-command branch.

| Weights | Clip ±5 | First denoiser output | Final latent | Decoded RGB |
|---|---|---:|---:|---:|
| EMA (exported) | yes | 2.42e-10 | 0 | 0 |
| EMA | no | 2.42e-10 | 4.58e-5 | 1.49e-7 |
| Raw | yes | 3.53e-4 | 0.0451 | 4.50e-4 |
| Raw | no | 3.53e-4 | 0.1092 | 3.59e-5 |

The commands reached the model. The exported denoiser was already almost
insensitive before sampling. At native EMA decay 0.9999, the initial
weights retain a theoretical coefficient of 0.9999^24 ≈ 99.76% after 24
updates. Disabling clipping yielded peak absolute standardized latent
1119 on the recorded EMA branch without meaningful RGB sensitivity.
Neither switch demonstrates better forecasts; no policy settings changed.

## Independent Arena control

Ran both exported policies in separate processes in the shared interpreter without the
patched source directory, with `C` pointing at `configs/robotics/so101/cube_stack`:

```bash
NEXUML_SO101_MODEL=lewam python -I -m nexuml evaluate world-policy --scenario-file "$C/evaluation.py" --device cuda:0
NEXUML_SO101_MODEL=lewam python -I -m nexuml evaluate action-policy --scenario-file "$C/evaluation.py" --device cuda:0
```

Newton stack benchmark seeds 10000–10049: **0/50 successes for each policy**,
Wilson 95% 0–7.13% each, mean length 120. No observed success difference.

| Objective | Rollout seconds | Steps/s | Decoded action p50/p95/p99 (ms) |
|---|---:|---:|---|
| Joint | 88.47 | 67.82 | 1.00/12.16/12.92 |
| Action only | 87.90 | 68.26 | 1.03/12.15/12.72 |

Rollout timing excludes environment setup and teardown. Each run reported
peak Torch CUDA allocation of 20,095,488 bytes (not total simulator VRAM).
No native truncation or violation counts were supplied. This closes the
functional run only; control and forecast quality both failed.

## Playback

The original packages failed `play`: their history declared raw RGB despite
receiving normalized CHW video. NexuML `036d9638` and NexuLibrary `471daf0`
preserve the video modality without relaxing physical RGB validation.
Re-exported both checkpoints; each matched its original package bitwise on
ten seeded CPU ticks across two lanes with a selective reset after tick four.
These new exports completed 32 Newton transitions each at seed 166, both
headless and with `--viewer viser` (port 8081 released). The benchmark
above belongs to the original packages. Re-export older checkpoints before
using the updated scenario.

The same two video packages separately ran the native Arena factory on
development seed 166. Both scored 0/1 in 120 steps. Decoded action p95
was 11.92 ms joint and 11.69 ms action-only.

```bash
NEXUML_SO101_MODEL=lewam python -I -m nexuml play world-video --scenario-file "$C/evaluation.py" --device cuda:0 --seed 166 --steps 32 --viewer viser
```

SHA-256:

```
VAE checkpoint     c7c87904f1c90aae23a116130b60851e0b0d89af3c8e3033634db3e8bbb97626
joint checkpoint   5c35ba7669f8e72e1a463ebb16bee1b0e74e1513c24b69a8f688948eb6470ace
action checkpoint  7f153c6e7844860d1a457f039f1ae02d2021df51ce6d6b887a18693f80f6bbb6
joint package      01660848871bc8466895c443918627892f383d9b0fae670e2c40ac4bd6cdb97c
action package     f90318e8afb2c182175bd9b78404f2e6d2eb39e3708a8cf818a717fb2aa4475e
forecast JSON      acf54698f5689fbae09e4c46012597c9e74928b4542372960b739768e1cb73c0
shuffled JSON      c1467ed37ac03e9e2f43902733e092f720c3e1892821655568c8f0062fc0f0c7
world-video        0a2e534ee3ad92aaa04646a203cdc542e4427bb75b60b0a6885dc0ea03426f0b
action-video       04e52830a746a31b13ddb45ce4f33e2c30f38a63521196c05b8eabb2b364db87
```

## Calibration and RGB retention for future object scoring

The native counterfactual replay now retains both cameras' intrinsics and
world poses at the restored start and each subsequent tick. The optional
`score --rgb-output FORECASTS.pt` saves aligned truth, conditional,
shuffled, ignored and copy-last pixels at 350/400 ms and identifies the
checkpoint, trace, cameras and crop configuration.

On development seed 166, four restored branches agreed on initial
calibration. The front camera stayed fixed and the wrist moved 9–55 mm
across branches. Projecting the measured cube center into the native
RGB placed it within 1.29 pixels of the front red-mask box center
in all 36 branch ticks (including the repeated start). The point was
in frame in the wrist view too, but only 16/36 wrist frames had a red
mask and only one box contained the projected center within one pixel.
These are checks against development truth, not a way to infer depth
from forecasts. On one previously scored branch receipt, the RGB files
recomputed every reported RGB MSE within `1e-6` of its archived value.
The future poses are truth for evaluation; they are unavailable to a
forecast reader. A fixed-front-camera probe fit the extent of a nominal
40 mm cube to the red-pixel bounding box without depth or future pose
inputs. On three development captures it placed only 33/95, 11/115 and
8/64 frames within 25 mm of the measured center. The separated-lift
capture had 3/10 raised frames within 25 mm. All counts include
occluded frames; a nonempty red mask does not establish a correct box.
The readout did not advance to forecast scoring. Both quality gates
stay open.

### Frozen RGB readout: development validation

Fit the same small front-RGB regressor twice with 832 optimizer updates
and seed 73. The first fit used 3,317 labeled frames from starts
1100–1154. The follow-up added starts 1255–1304, reaching 6,236 frames.
Only measured cube-center labels entered training; inference takes
front RGB alone. On 50 separate recorded parents (1365–1414), the
expanded readout placed 2,822/2,891 frames within 25 mm, including
454/487 lifted frames, and had 7.82 mm median error. The original
readout gave 2,635/2,891, 385/487 and 11.99 mm. The expanded readout
passed the predeclared demonstration-frame floor of 90% overall,
90% lifted and median at most 10 mm.

With the readout frozen, run the archived joint model on development
parent 166, using the same noise for recorded, open, push and hold
and their shuffled and ignored controls. Predicted displacement uses
the difference between the readout on the predicted image and on the
shared start image. At 350/400 ms, conditional displacement errors
spanned 70–161 mm versus 0.3–57 mm for copy-last; copy-last won all
eight comparisons. Applying the readout to measured future RGB gave
3–21 mm errors. Conditional RGB also lost every camera/horizon
comparison to copy-last. This is one development parent with
correlated branches, not an independent forecast qualification.
No held-out forecast or test parent was used.

Repeating only with the raw denoiser instead of EMA lowered mean
conditional displacement error from 104.87 to 77.45 mm and mean RGB
MSE from 0.261 to 0.137. Copy-last stayed at 24.87 mm and 0.00214
MSE, winning all the same comparisons. The raw conditional also lost
to its ignored-action control on both means. The EMA choice does not
explain the forecast quality failure by itself.

Encoding and decoding measured future frames through the frozen VAE on
the same four branches gave mean RGB MSE 0.00243 (front) and 0.000275
(wrist), compared with 0.338 and 0.184 from the conditional forecast.
Readout displacement error using reconstructed start and future
frames was 22.32 mm (measured RGB: 9.93 mm; copy-last: 24.87 mm).
The decoder retained some object motion; most of the RGB error in this
probe arose before decoding. This comparison uses future frames only
to diagnose reconstruction and does not qualify a forecast.

On the same development parent, initialize the raw model at diffusion
timestep 30 from the encoded last observed RGB plus matching noise
and apply ten native updates to zero. This uses only past RGB for the
initialization. Mean front/wrist MSE dropped from 0.155/0.120 at the
full-noise endpoint to 0.00312/0.00316, but both exceeded copy-last
(0.00139/0.00288). Displacement error fell from 77.45 to 52.89 mm,
versus 24.87 mm for copy-last and 51.41 mm when ignoring actions.
Copy-last won all eight displacement and all sixteen RGB comparisons.
The result does not justify changing the sampler or scoring held-out
forecasts.

`qualification-follow-up/wam-readout-first` and
`qualification-follow-up/wam-readout-expanded` under the
[handoff evidence directory](../../../../../NexuLibrary/reports/robotics/implementation-handoff-checks.md)
contain the frozen weights, per-frame measurements, launch scripts,
checkpoint and trace identities, and reports.
