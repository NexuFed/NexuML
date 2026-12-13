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

```
checkpoint SHA-256  fe95bb024b6fcfde37b432e760973417a44214ae506fced22a33e7a033f0d5df
package SHA-256     1861df914b7971f565293877322497fc2f52592d186482ff769e70d34c059679
```
