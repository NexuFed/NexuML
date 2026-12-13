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

## Independent Arena control

Ran the exported joint policy in the shared interpreter without the
patched source directory, with `C` pointing at `configs/robotics/so101/cube_stack`:

```bash
NEXUML_SO101_MODEL=lewam python -I -m nexuml evaluate world-policy --scenario-file "$C/evaluation.py" --device cuda:0
```

Newton stack benchmark seeds 10000–10049: **0/50 successes**, Wilson 95%
0–7.13%, mean length 120. Rollouts took 88.47 s (67.82 steps/s excluding
environment setup and teardown), decoded action p50/p95/p99 1.00/12.16/12.92 ms,
peak Torch CUDA allocation 20,095,488 bytes (not total simulator VRAM).
No native truncation or violation counts were supplied. This closes the
functional run only; control and forecast quality both failed.

SHA-256:

```
VAE checkpoint     c7c87904f1c90aae23a116130b60851e0b0d89af3c8e3033634db3e8bbb97626
joint checkpoint   5c35ba7669f8e72e1a463ebb16bee1b0e74e1513c24b69a8f688948eb6470ace
action checkpoint  7f153c6e7844860d1a457f039f1ae02d2021df51ce6d6b887a18693f80f6bbb6
joint package      01660848871bc8466895c443918627892f383d9b0fae670e2c40ac4bd6cdb97c
action package     f90318e8afb2c182175bd9b78404f2e6d2eb39e3708a8cf818a717fb2aa4475e
forecast JSON      acf54698f5689fbae09e4c46012597c9e74928b4542372960b739768e1cb73c0
```
