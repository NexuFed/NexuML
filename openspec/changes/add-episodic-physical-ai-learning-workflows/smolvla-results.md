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
