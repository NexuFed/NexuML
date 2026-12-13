# LeWAM port and staged training probe

NexuML `da715d89`, NexuLibrary `7271b8c` (stage restore) and `021fecc`
(forecast diagnostics). Same workspace Python and lock as the [baseline](baseline.md),
LeRobot 0.7.1, RTX 4080 SUPER. Training used local sources for the three
[patches](patches/) against `lukehollis/lerobot-lewam` at
`5639900ea73b9fd4c684eb7dd84c9af23bf3be5d`. The baseline records the 85
upstream tests. No site-packages edits. This verifies the patch, not
installation from a published revision or worker reproducibility.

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

## Predictive quality

`python -m nexulibrary.robotics.evaluation.forecast world2.ckpt forecast.json`
on CPU, seed 7. The 107 complete overlapping windows of episode 1 are one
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

## Restored-state counterfactuals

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
