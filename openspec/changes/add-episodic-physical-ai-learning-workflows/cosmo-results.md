# Cosmo native-path probe

NexuML `53723157`, NexuLibrary `13a3102`, same interpreter and lock as the
[LeWAM probe](lewam-results.md). Used the local patched `cosmo_small_wam`
source at upstream `7756096d0d7f794dc062d0f67a6ae3fb8d0e9180`.
No released weights, DINO or language encoder were exercised.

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
