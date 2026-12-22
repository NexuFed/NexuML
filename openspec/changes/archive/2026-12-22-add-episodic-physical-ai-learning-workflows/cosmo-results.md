# Cosmo native-path probe

NexuML `53723157`, NexuLibrary `13a3102`, same interpreter and lock as the
[LeWAM probe](lewam-results.md). Used the local patched `cosmo_small_wam`
source at upstream `7756096d0d7f794dc062d0f67a6ae3fb8d0e9180`.
The initial diagnostic used no released weights, DINO or language encoder.

## Released stack91 checkpoint and continuation

NexuML `3002ce16`, NexuLibrary `21bd68d` (fit began during the partition
guard change), shared `.venv` and local patched source as above. The
original `Mandred009/cosmo-wam-so101-cubes` metadata still returned HTTP
401. After basic no-DINO and DINO probes, used the public MIT stack91
alternative allowed by the design. Pinned Hub revisions in `baseline.md`;
all six downloaded weights including SmolVLA matched Hub SHA-256:

```text
stack91 wam.pt      2b1725855ff21ad605f9fe599744541f14f4db5dd8618cce57a0889ccd108355
stack91 vae.pt      99fd9702316e537a64394a38e16115bbc74adaa294d056870f5a9b5059d7852f
DINOv2-small        ae1e99fcefd534ed978cdeb8326f08030c96e28b7a81ffcbc98a857c84d14be1
Qwen2.5-0.5B        fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe
SmolVLA base        7cd549ac2351fb069c0ddb3c34ad2d09cfc92b56a15dccdfc2e41467aaca01eb
SmolVLM2 backbone   b9bfd456c9472c0acd5719d6e514c4b859891af205ee1a736552fd3497b8b0c3
36.ckpt             86985ed2603b231beb15971310c8952a3ce6a96a9a71030c99775346f56b6740
72.ckpt             b4c412d3b81c136b38ac8f8f5c2d8dbdfa7d322ff7bfca5ab32b38b44a6d9b34
pipeline.package    6fa7edb82113f302ccd56b7bb8227cc10b248facdda302532ac1ce7f32ee1289
```

`HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2`, `NEXUML_SO101_DATA` pointing to the
162/166 Lance pair and `NEXUML_SO101_COSMO_MODELS` containing `cosmo/`,
`dino/`, `qwen/`. Called `cosmo.model.scenario()` as `cosmo-native-probe`,
`NexuSession.fit()` and `trainer.save_checkpoint()` on CUDA, seed 7,
batch 2, LR 1e-5. The release initializes both raw and EMA from the same
inference weights, with frozen statistics, 10 blocks of width 512, eight
history, action and future ticks, 384-wide DINO and 896-wide Qwen.
No Isaac import. Peak Torch allocation 2,465,626,624 bytes.

First `max_steps=36,max_epochs=2`; requesting 72 with the same epoch cap
stopped at 36 with identical tensors. Excluded that export. Retried from
the original 36 with total limits 72/4. All 188 optimizer slots advanced
36→72, all 188 raw and 188 EMA tensors changed, scheduler reached epoch
2 and both checkpoints contained CPU and CUDA diffusion RNG. This proves
state continuation, not batch-order equivalence to uninterrupted training.

Exported with `cosmo.policy.main()` and loaded in an isolated interpreter
without patched imports. Seed 7, two lanes, constant 0.25 inputs with arm
lower limits −1 rad, reset lane zero after tick four. All seven CPU actions
matched checkpoint inference bitwise with matching thread counts; final
ticks `[3,7]`. Three threads during reconstruction failed exact equality
against the two-thread export. Combined with the synthetic mismatch tests
below and [LeWAM results](lewam-results.md), this verifies packaging and
resume, not a clean installed WAM lock, worker support or successful control.

### Held-out objective and control

With the same 86 seed-166 test windows (43 ordered batches of two, seed
7 reset per model), `denoising_losses(training=False)` averaged 5.401238
for published weights versus 5.396219 for step-72 EMA. Frame/action/state
components were 0.708539/4.451603/0.241096 versus
0.707433/4.448322/0.240464. One episode with overlapping windows cannot
establish generalization.

```bash
NEXUML_SO101_MODEL=cosmo OMP_NUM_THREADS=2 HF_HUB_OFFLINE=1 .venv/bin/python -I -m nexuml evaluate "$RUN/policy" --scenario-file ../NexuLibrary/configs/robotics/so101/cube_stack/evaluation.py --device cuda:0
```

Independent Newton Arena, starts 10000–10049: **0/50** (Wilson 95%
0–7.13%), mean length 120. Rollouts 116.765 s, 51.39 steps/s; decoded
action p50/p95/p99 3.55/28.30/29.49 ms; peak Torch CUDA allocation
9,249,591,808 bytes. No native return, truncation or violation counts
reported. The runtime samples ten DDIM steps, replans every three model
ticks and holds absolute targets on intervening 20 Hz ticks. This is
the functional fine-tuning check with the maintained public alternative;
neither the inaccessible cubes release nor learned control passed.

Matched base control: rebuilt the same pipeline, strictly replaced the
188 differing WAM entries with the original published weights and checked
every entry before export. Package SHA-256
`5db564bf2df69a2afd18701f0eca1ca3672dc042088b2bdea2189d3c5054ee22`.
Identical command with `$RUN/base`: **0/50**, same interval and length,
121.058 s, 49.56 steps/s, p50/p95/p99 3.71/30.41/33.46 ms and
9,249,591,808 peak Torch CUDA bytes. No observed success gain.

### Wrist ACT control

Trained scratch `cube_stack/act.py` on the same successful 162/166 Lance
pair, seed 7, batch two, `NEXUML_SO101_VIEW=wrist`, CPU, two threads,
72 updates over at most two epochs, LR 1e-4. Test ACT loss 0.997265 is
not on the native WAM objective scale. Checkpoint SHA-256
`93b041124e9f4049274584c76e4123d552743f131e7ec799fd76383f1a60f23e`;
package `302b220fdc34ab303adcedaffa585ba55ecf2f0fb07e698518ee2ad9f7a43002`.

Both use the wrist rather than front RGB and issue six commands at
20 Hz. ACT uses the current wrist and joint observation, predicts eight
commands and replans every four ticks. Cosmo uses pretrained features,
language and temporal context at 15 Hz. Both replan every 200 ms, but
matching the update count and scene does not match training compute,
pretraining or the number of resampled windows.

Repeated the Arena command above with `NEXUML_SO101_VIEW=wrist` and
`NEXUML_SO101_MODEL` unset, installed NexuLibrary `75b596f`. On the same
10000–10049 starts, ACT scored **0/50** (Wilson 95% 0–7.13%), mean 120
steps, 71.473 s, 83.95 steps/s, p50/p95/p99 0.27/3.28/3.64 ms and
1,221,311,488 peak Torch CUDA bytes. All three policies failed all
starts. The observed paired success differences are zero; these trials
do not establish equivalence or useful control. Timings are local
diagnostics, not dedicated-host benchmarks.

### Shared manifest stress check

NexuML `07e6aa1e`, NexuLibrary `1355b72`, same shared interpreter,
offline CPU with patched WAM sources. Used the five [paired recordings](smolvla-results.md)
plus three unsuccessful reverse attempts (163, 164, 167) **only in test**
for a reader check. The standard and Lance exports contained 802 frames.
With `NEXUML_SO101_DATA` pointing to Lance, built the SmolVLA, LeWAM VAE
and released Cosmo sources from their scenarios, read the first and last
window in each partition. All selected train 0–2 and test 3–7. SmolVLA
and LeWAM each returned 331/471 windows and Cosmo 245/348 at 15 Hz.
No training or quality estimate used this eight-episode fixture.

The first Cosmo build rejected paired starts. The reader now distinguishes
instructions within a reset group; duplicate group/instruction pairs still
fail and `SO101PlacementSource` rejects groups or seeds crossing splits.
Placement and forecast tests: 47 passed, 3 skipped, including missing and
changed partitions, duplicate cases and the interleaved 13-episode fixture.
For the optional prepared view, converted the original 162/166 HDF5 pair
at the released VAE resolution and built `CosmoWindows` using
`NEXUML_SO101_COSMO_VIEW`. The saved IDs were 162/166 and native counts
71/86. Calling the upstream reader with the unmodified release settings
instead looked for the author's data directory; both training and forecast
disable that external cache. This is data-path evidence, not mixed-prompt
Cosmo deployment: its existing policy export requires one training prompt.

### Native adapter parity

CPU, two threads, offline, seed 7 reset before each call. Restored
`72.ckpt` and compared its EMA to every WAM state entry in the export.
On seed-166 test windows 7 and 85 (full history and a terminal masked
target), native `denoising_losses(training=False)` and both expanded
Lightning loss entries agreed exactly (4.9546 rounded). On window 7,
encoded the first eight wrist images through the exported VAE and used
the first seven raw deltas and current measured state. Maximum difference
from native normalized history and instruction was zero. Sampling the
export versus `wam_sample` on native `WAMDataset` inputs including DINO
gave zero maximum difference over all 48 denormalized action values.
Both used ten DDIM steps; this does not assert equality with a 50-step
sampler. `test_cosmo_package_clock_and_relative_target` separately checks
15/20 Hz holds, bounded arm deltas, jaw commands, invalid limits and reset.

### Independent forecast viewer

NexuLibrary `5a01d39`, label spacing `40bf814`. With patched source
available in the same interpreter:

```bash
python -m nexulibrary.robotics.evaluation.forecast "$RUN/72.ckpt" wrist.json --device cuda --model cosmo --watch 18383
```

The two-future-tick diagnostic on CPU (4.ckpt below) gave byte-identical
JSON with and without loopback Viser, 78 complete windows, SHA-256
`73838deec77f5d905fef4e866adc8d19185e295556c4add959e9fff7b2adc79c`.
The port was reusable. All 78 panels rendered separately. The alignment
test checks unpadding, raw units, next states, action times and exclusion
of future commands from policy-mode sampling.

On released step-72 EMA, `evaluate_cosmo` with a panel capture callback,
CUDA and seed 7 produced 72 complete windows at model frames 7–78
(seed 166, one test episode), without Isaac. Inspected the rendered board.
Raw rows SHA-256 `89e8631e702eb6c5bf444af079904e142c121f0fec2c4bc280c3495d7402810d`.
At +67/+533 ms RGB MSE was 0.030529/0.055444 vs copy-last
0.000318/0.001583. Five-arm-joint MAE was 31.68/27.98 degrees vs holding
1.11/7.01, jaw MAE 31.73/29.62 percentage points vs 2.04/15.67.
World-mode predictions use the recorded deltas; the separate policy
sample only sees history. Unclipped forecasts include impossible joint
values. Diagnostic support passes; forecast quality fails.

## Initial diagnostic

On the successful 162/166 stack pair, native `encode_episode` with a
diagnostic downsampler gave identical fields for standard LeRobot and
Lance. The causal 20 to 15 Hz view retained 71 commands/72 observations
for train and 86/87 for test. A 12-episode fixture exercised all three
partitions and native terminal masks. A separate 13-episode storage test
covered VAE and DINO byte accounting and isolation across builds.

With CUDA hidden, used the Lance view and seed 7 to exercise real native
modules initialized randomly: 32 px VAE, depth 2, width 8, four latent
channels; one 32-wide two-head WAMDiT block, two history and two future
frames, eight actions, fixed eight-dimensional instruction embedding,
20 noise levels, 10 sampler steps. This tests adapter mechanics only.

The renamed scenario trained to two updates and resumed to four. 114
state entries changed across raw and EMA weights. The mid-epoch loader
does not guarantee exact next-sample continuation. A fresh isolated
process loaded the inference package without patched sources. Seven ticks
on two lanes matched checkpoint actions bitwise, including a selective
reset after tick four (final ticks 3 and 7). No Isaac import during fit
or reload.

The same package completed 32 native Newton transitions at seed 166
headless and with Viser. Used `NEXUML_SO101_MODEL=cosmo` and the same
`play` command as [LeWAM](lewam-results.md#playback). Port 8081 released.
This was a playback check, not an Arena score.

Separately, on the same package, a single development Arena condition
(seed 166) ran 120 steps, 0/1 successes, decoded p50/p95/p99 latency
1.15/8.09/9.63 ms. This checks execution with diagnostic weights only.

```
checkpoint SHA-256  fe95bb024b6fcfde37b432e760973417a44214ae506fced22a33e7a033f0d5df
package SHA-256     1861df914b7971f565293877322497fc2f52592d186482ff769e70d34c059679
```

### Checkpoint identity

Repeated the CPU probe with NexuLibrary `52c5875`. The training scenario
records SHA-256 for both native artifacts. Mismatched model and dataset
paths failed before model construction. Replacing either file at the
same path failed before encoding and when restoring the four-step
checkpoint for export. Restoring the original files reproduced all seven
ticks exactly against the isolated package. Historical configurations
without hashes do not establish this identity. External DINO and language
model revisions remain outside this check.

```
VAE                 40fa06789b7206b228be233b237ff25c47ecba65e3345f540701573a0734afc2
WAM                 81317ae2bb522e6cce33b75e33c4fd2c0ebff2c667d592200804c463eb82d55d
checkpoint          1840f8dd77af4650ef78758cd3b2ef2be12bb51b61f3bc717140a8aba2998747
package             8848dcc061f9ecaee05b94fa5aefc8b0856fd214b552b1de87f09d778bde07b4
```

### Optional DINO path

NexuLibrary `c6fdd45` moved the policy contract checks ahead of training
and verified DINO width and grid. A second randomly initialized encoder
of identical shape still passed restore. `ab81bac` records local encoder
and tokenizer digests at scenario creation and checks them when used.
The same substitution now fails checkpoint restore. The standalone
package still ran with the substituted directory, and matched restored
checkpoint actions exactly after the original encoder was put back.

Repeated the CPU probe on the same Lance episodes with 64 px VAE input,
64 frame tokens and a local, randomly initialized one-layer DINOv2
(width 16, two heads). Both checkpoints restored all 133 stage tensors
exactly, including EMA and diffusion schedule. All 62 optimizer entries
advanced from step 2 to 4. The callback restored the saved CPU RNG after
deliberate reseeding. The resume was mid-epoch; exact batch order was
not verified. Isolated package parity covered seven ticks and two lanes,
resetting only lane zero after tick four. No released weights or Qwen
inference were involved. The placement suite passed 40 tests with three
skips using patched sources, 38 with five skips without them.

The DINO package completed 32 native Newton transitions at seed 166
both headless and with Viser. Port 8081 was available after both runs.
Both stopped at the step limit before an episode ended.

```
DINO weights        43e992454d2182b08339dc5b47449d1161eecb51a151e8550c79015c9238183f
checkpoint          22a3653a56e4067f89ef66eb9e62deb8a552ded0c577b96ee5347997172e7da7
package             57bc970f4c33e765bf5f878809e51115f7ee8f7f09df7776b00682c7b8250b7f
```
