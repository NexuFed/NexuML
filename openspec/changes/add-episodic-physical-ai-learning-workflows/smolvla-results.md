# Shared-runtime native policy checks

NexuML `6a5439fc`, NexuLibrary `40bf814` plus identity and loader checks
in `74682a0`. Same `.venv`, lock and successful Lance train/test captures
162/166 as [Cosmo](cosmo-results.md). See [baseline](baseline.md) for
approved Hub commits and licenses, and the Cosmo report for file hashes.
Both local SmolVLA and SmolVLM2 directories supplied weights, configuration
and tokenizer files. `HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=4`.

`smolvla.model.scenario()` with CPU, batch one, seed 7, FP32, Adam
LR 0.0001, `max_steps=2`, then `NexuSession` with the full step-two
checkpoint and `max_steps=4`. No Isaac import. Native expert-only and
state-projection training, frozen vision, no LoRA: 99,880,992 of
450,046,176 parameters trainable. All 155 optimizer entries advanced
2→4; 122 state tensors changed. Final logged train losses 1.2416 and
1.2338 on different batches. Mid-epoch data order was not restored.

```text
2.ckpt   b56ebd1889781c250357fdc75cdd2583b71bef67db212ac7ab8a574bafec9ab5
4.ckpt   49c209da9b755f63c6b2f81198a87e2acb9507e9c7b989c01d7423ae32e13736
package  9afe76c4c4e88b50966f43e04d53799936d0688609515ba78a06689c7ffa98bb
```

Rebuilt the native LeRobot processor pair with training statistics.
On the first and last of 116 test windows (0 and 49 padded commands),
resetting seed 7 gave identical native and adapter per-example losses
1.7963 and 0.9971 (rounded). All 155 trainable tensors received finite
gradients. Native `predict_action_chunk` and postprocessing versus
`SmolVLAChunk` gave zero maximum error on both 50×6 outputs.
Fresh isolated package and checkpoint processes matched all seven seeded
ticks on two lanes with constant 0.25 inputs and lane zero reset after
tick two. Final cursors `[1,3]`. This single-instruction smoke test
does not qualify runtime language switching or control.

The shared `PreTrainedModel` loader now defaults to no remote code and
checks explicit opt-in and pinned revisions. Cosmo reuses it for local
Qwen without the single-input forward; native VAE, DINO and WAM handling
is unchanged. Repeating native parity after the loader change gave the
same zero errors. Saved recipes reject substituted tokenizer or weight
files; older checkpoints without hashes cannot prove asset identity.
Compatibility, placement and forecast tests: 57 passed, 3 skipped with
patched sources. Compatibility and placement: 53 passed, 5 skipped without.

ACT uses native scratch weights without a pretrained visual backbone.
[LeWAM](lewam-results.md) trains its VAE then freezes it for masked
denoising. [Cosmo](cosmo-results.md) trains WAMDiT and tracks EMA with
frozen feature encoders. All use typed native stages in the same session
and optimizer lifecycle; WAM imports still require the local source patches.

## Paired instruction smoke

The shared chunk runtime (`23f5ec75`) replans on a changed declared
observation. `tests/core/test_arena_policy.py` (17 passed) checks selective
queue replacement. `tests/core/test_lerobot_data.py` (73 passed) includes
ACT and Diffusion native loss, partial resets, two sequential outputs and
three-lane isolated package replay with the dataset moved and simulator
imports forbidden. See the linked WAM results for latent and visual history
and clean reload parity. The previous single-instruction SmolVLA package
still initialized with no context field.

Scripted reverse collection succeeded on 162, 165, 166; 163, 164 and 167
failed or aborted. Exported the three successful reverse captures and
original forward 162/166 to both readers. Lance: 331 training frames
(162 both, 165 reverse), 232 test frames (166 both). GPU FP32 fit, batch
two, seed 7, 12 updates. SHA-256:

```text
checkpoint 186df8bf49b024287630b9226f6ac73de9deb152ad89f6b1046b0dfbb3b22679
package    e35c506666aaa12af4ed77d7494397d698afbd0b601e3ec03dd5f5367f2e36e7
```

Isolated CPU reload, four threads, seed 7. First frame of both test
episodes: tokens and attention masks equal to the native processor,
maximum postprocessed error zero across 600 sampled action values.
With identical 0.25 inputs and fixed noise, changing only lane zero's
order changed its first action by 0.0075 maximum, lane one by zero.
Switching mid-chunk gave cursors `[1,2]` and preserved lane one's queued
command. This checks conditioning, not task competence.

NexuML `23f5ec75`, installed NexuLibrary paired implementation `59aac12`.
Ran the same package in two fresh CUDA processes with the original
10000–10049 conditions, `HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2`,
`NEXUML_SO101_MODEL=smolvla NEXUML_SO101_ORDER=reverse` then `forward`:

```bash
.venv/bin/python -I -m nexuml evaluate "$PACKAGE" \
  --scenario-file ../NexuLibrary/configs/robotics/so101/cube_stack/evaluation.py --device cuda:0
```

| Native goal | Success (95% Wilson) | Mean steps | Rollout seconds | Steps/s | Action p50/p95/p99 ms |
|---|---:|---:|---:|---:|---:|
| Blue on red | 0/50 (0–7.13%) | 120 | 209.54 | 28.63 | 0.36 / 94.72 / 98.68 |
| Red on blue | 0/50 (0–7.13%) | 120 | 208.89 | 28.72 | 0.34 / 94.50 / 97.88 |

Both reported 970,407,936 bytes peak Torch CUDA allocation. Tail latency
exceeded the 50 ms control period. The 12-update smoke failed both goals;
neither an adequate-budget fit nor generalization to unseen instructions
is established.

## Held-out wording diagnostic

Recompiled the paired 12-update policy above with its own normalization
and native processor. Preserved both original token/mask rows and added
“Stack the red cube on top of the blue cube” and its reverse as rows 2/3.
All four rows matched native per-text preprocessing. Of 506 state entries,
only tokens and attention masks changed. CPU first commands matched the
native sampler on all four lanes. Changing lane zero's wording produced
cursors `[1,2,2,2]`; all three unaffected second commands matched exactly.
Four-prompt package SHA-256
`9b9e5e6d74f7e2f4cda6ed423ddec8c17b3b86e9134bbbbdac0be87a2b4d45cb`.

Separately restored the archived checkpoint and both released weight
files after verifying their SHA-256 digests. The ordinary `--paraphrases`
export (`c2dae893110208a6301727832f616147fad8e1fa884de88d042705135ea8d8f2`)
matched all 506 state entries exactly on isolated CPU reload without Isaac.

Two development passes at seed 166 used one package, four conditions
and identical initial joints and cube poses within each pass. Verified
the Arena instruction against the observation index and chunk context
at every tick of the second pass. Both reverse prompts reached the
approach and grasp proxy at 0.45 s; neither forward prompt reached
approach. No lift in either pass. Reconstructed all eight 120-tick
failure traces. This is one repeated layout, not eight independent starts.

```text
Report SHA-256, original and instrumented
0f0a73c92b26c24999e5c9f78581307483ce6e72f0f947010ee2a3f79200a33b
eabefc982bbb34c45608c3e3ff093598a4577703895576d23c062de429145ba7
```

NexuLibrary `e38ef74`: ordinary headless `nexuml play` completed eight
ticks at seed 166 for each of the four orders using package `9b9e5e6d…`.
With paraphrases enabled, policy capture at 2530 still used only the
canonical labels (forward via the existing export default, reverse via
the recorded task). Both files matched the package digest and reset
group, with identical initial cube poses and different command streams.
Verified all 240 applied targets and transitions. Both attempts failed.

```text
HDF5 SHA-256
forward 34492339428b131e3e027d206e0dd354ebe4f828b18cf9cd0997063e7513d3bf
reverse be37f284806595fd2cc374f0f2dcfe6f6862c741ada6782e3b828846e5022d34
```

NexuLibrary `159e6b5` defines the prospective paired 20,000-update
comparison. It requires a qualified stack teacher; the smoke checkpoint
cannot establish physical instruction following.

## Autonomous capture and playback

NexuML `708942c0`, NexuLibrary `8335f5c`. The paired package omitted
evaluation options. Collection previously failed before launch; it now
supplies its own single-episode settings before resolving the environment.
Placement tests: 46 passed, three simulator cases skipped.

Ran `python collect.py OUTPUT --policy PACKAGE --seed 166` in
`so101/cube_stack` once per order, adding `--reverse` for blue on red.
Both produced 120 finite six-axis commands, native truncation and no
success. Both retained the same package SHA-256 and reset group. With
`NEXUML_SO101_MODEL=smolvla` and the matching `NEXUML_SO101_ORDER`,
`nexuml play PACKAGE --scenario-file evaluation.py --device cuda:0
--steps 32 --seed 166` finished headless forward and with `--viewer
viser` reverse. These were unscored playback runs.

Exported both failures as test only, with the original 96-frame seed
162 capture as train. Standard LeRobot and Lance matched exactly on
metadata, instructions, provenance, both truncations and all 336 ACT
windows including padding. No policy trained on this diagnostic export.

```text
HDF5 SHA-256
forward 6f4952b361385ab67ef74ab3e8007bdb62d8aad43e2f4066312d2d13dc1688f4
reverse c3b9f81e64bf7f2f5ebf452e021c6c7ea836d2331fc2045cd44558dfaf3c95ec
```
