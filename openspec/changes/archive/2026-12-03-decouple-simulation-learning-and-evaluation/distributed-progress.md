# Distributed RL implementation ledger

Baseline: `fdf6ad93`. OpenSpec starts at 35/44 tasks complete. Preserve previous
native and viewer evidence; none of it qualifies co-located DDP.

- [x] Prove two real CPU/Gloo ranks against single-process PPO with matched
  minibatches. Check rank seeds, global counters, resume and failure.
- [x] Exercise the lifecycle through two CPU Ray Train ranks and run the
  available one-rank NCCL preflight. Multi-GPU proof stays separate.
- [x] Test available device placements and native snapshot evaluators.
  Keep live viewing optional and preserve the existing Kit playback path.
- [x] Measure equivalent co-located Isaac and RSL-RL at larger vector widths.
  Record throughput before deciding whether an optimization is warranted.
- [x] Run integrated regressions and record exact commands and outstanding
  resource gates; leave unqualified acceptance tasks unchecked.

Available locally: one RTX 4080 SUPER and the existing pinned Isaac runtime.
Two local CUDA devices, real robot episodes, and an operator-side WebRTC
client are not available here. Remote Ray capacity must be checked through
the approved job workflow, not node access or idle inventory.

## Learner milestone

- Two real CPU/Gloo ranks consumed 32 global Cartpole frames in two
  rollouts. Both actor and critic matched across ranks bit-for-bit and agreed
  with single-process replay of exact minibatch unions (separate GAE
  trajectories, same normalization), within `atol=2e-6, rtol=2e-5`.
  Each Adam optimizer reached eight steps. Partial resume restored both
  optimizers, built environments from fresh disjoint seeds, and completed the
  remaining 16 frames. An injected step exception on rank 1 stopped both
  ranks before any update.
- Actual Ray Train (2.57.0), two same-host CPU workers: frame-based fit,
  rank-zero package/checkpoint, and resume from a completed 32-frame
  checkpoint to 48 frames / 24 combined optimizer steps. Not multi-node.
- One actual CUDA/NCCL rank passed scalar and 1 MiB all-reduces. The
  two-local-rank probe stopped at device assignment: one visible GPU. The
  Ray Jobs HTTPS version request failed certificate validation with the
  default trust store (curl 60); `RAY_CA_BUNDLE` was not supplied. No TLS
  bypass, cluster changes, or implicit retries.
- Native Isaac snapshot process passed on CUDA after publishing its receipt
  before primary Kit teardown. The first attempt used a returning Kit close
  and segfaulted during Python finalization. The Ray GPU evaluator uses the
  same fresh child boundary, not Kit in the Ray task process.
- Regression: **169 passed**, including opt-in real Ray Train, bounded
  action likelihood parity across four dtypes, and CUDA validation. Eight
  existing native transition, SO-101 action, and terminal pixel gates passed.

```bash
NEXUML_TEST_RAY_TRAIN=1 TMPDIR=/tmp/opencode OMP_NUM_THREADS=1 \
  .venv/bin/python -m pytest -q tests/execution/test_rl_ddp.py \
  tests/core/test_policy.py tests/core/test_isaac_webrtc.py \
  tests/core/test_isaaclab_preflight.py tests/core/test_isaaclab_definition.py

NEXUML_RUN_SIMULATOR_TESTS=1 TMPDIR=/tmp/opencode OMP_NUM_THREADS=1 \
  .venv/bin/python -m pytest -q tests/core/test_isaaclab_integration.py \
  -k 'snapshot_evaluator_uses_its_own_gpu_process or native_manager_and_direct_transition_oracle or native_so101_signed or terminal_pixels'
```

## Measured native throughput

On one RTX 4080 SUPER with Isaac Sim 6.2.0.0, Isaac Lab 3.0.0
(`70ab24fec3eabf51222817db0cdb5a4e7133bd7e`), Torch 2.11.0+cu130,
TorchRL 0.14.0, TensorDict 0.14.2, and RSL-RL 5.5.1. Both learners used
the same native SO-101 joint-reach task and reward, 32 ticks per rollout,
two PPO epochs, four minibatches per epoch, seeds 17 and 43, no visualizer,
and the same number of transitions within each pair. RSL-RL uses its
maintained unbounded Gaussian with the native action clip, one optimizer
and one gradient clip. NexuML uses a bounded squashed Gaussian and
separate actor/critic optimizers and clips. This is a throughput smoke, not
a new held-out learning-quality comparison.

Median over the two per-seed warm rates (discard rollouts 1–2 of each
12-rollout fit):

| Native environments | Frames per fit | RSL-RL frames/s | NexuML frames/s | NexuML / RSL-RL | NexuML collect/update per rollout |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 256 | 98,304 | 32,694 | 28,575 | 87.4% | 250 ms / 37 ms |
| 1,024 | 393,216 | 125,859 | 99,015 | 78.7% | 288 ms / 43 ms |
| 4,096 | 1,572,864 | 457,140 | 283,886 | 62.1% | 420 ms / 43 ms |

RSL-RL collect/update times were 225/26, 242/23 and 267/21 ms.
PyTorch peak reserved CUDA memory was 52/80/248 MiB for NexuML and
28/50/118 MiB for RSL-RL; the device-wide sampler observed up to
4,496 MiB (includes background and non-Torch allocations). No 90%
claim. Baseline NexuML rates were 24,920 / 81,171 / 235,663 frames/s;
relative rates varied with run ordering and native timing. Final NexuML
absolute throughput improved at all three widths. Do not infer a generic
distributed speedup or visual-policy throughput from this state-only run.
Fresh held-out replay at width 1,024 gave **0/64** final successes per
learner (32 episodes each for seeds 17 and 43, also zero at initialization).
All episodes timed out. Mean terminal joint error fell from 0.177 to
0.106 rad for RSL-RL and 0.164 to 0.141 rad for NexuML.
The timing budget did not reach the task's learning target. This does not
replace the previously qualified longer-budget state-policy evidence.

Nsight at width 1,024 measured 11,040 baseline NexuML stream syncs vs
3,592 RSL-RL (including launch/setup). The final NexuML trace measured
6,909 synchronizations and 88 ms in that API, down from 320 ms. Py-spy
at width 4,096 found
per-distribution recomputation/synchronization of fixed unit bounds and
the dominant native physics step. The targeted fixes preserve the bounded
sample, fresh likelihood and action-validation semantics, keep minibatch
metrics on the learner GPU, and skip publishing weights to the same
in-process actor. No terminal data, validation, or cross-device policy
barrier was removed.

Raw measurements: `/tmp/opencode/nexuml-wide-ppo-baseline-9IXF1K`,
`/tmp/opencode/nexuml-wide-ppo-candidate-gP8M1U`,
`/tmp/opencode/nexuml-wide-ppo-final-l1MxPL`,
`/tmp/opencode/nexuml-rl-nsys-Aydsvv`, and
`/tmp/opencode/nexuml-rl-cpu-samples-AutsrX`. Final Nsight/CPU–CUDA
transfer probe: `/tmp/opencode/nexuml-rl-final-profile-mY2YVs`.

```bash
for width in 256 1024 4096; do
  for seed in 17 43; do
    for backend in rsl-rl nexuml; do
      flock /tmp/opencode/nexuml-decouple-native-gpu.lock \
        env TMPDIR=/tmp/opencode OMP_NUM_THREADS=1 \
        .venv/bin/python scripts/isaaclab/so101_learning_comparison.py "$backend" train "$seed" \
        "$EVIDENCE/$backend-$width-$seed" --width "$width" --rollouts 12
    done
  done
done
```

For held-out replay, use the same `backend`, training `seed` and existing
output directory in `so101_learning_comparison.py "$backend" evaluate "$seed" "$OUTPUT"`.

### Two-node SO-101 scaling

`nex212-peer-bad1346c` used one RTX 4000 Ada per pod, the same task,
driver and pinned software, seed 17 with rank-local seed offsets, eight
rollouts of 32 ticks, and 64 minibatch updates per fit. Warm rates use the
slower rank's median collect-plus-update time after the first two
rollouts. These are aggregate physical frames, not per-rank rates.

| Layout | Global frames | NexuML frames/s | RSL-RL frames/s | NexuML / RSL-RL |
| --- | ---: | ---: | ---: | ---: |
| 1 × 1,024 | 262,144 | 105,561 | 118,993 | 88.7% |
| 2 × 512 (fixed global batch) | 262,144 | 96,971 | 112,294 | 86.4% |
| 2 × 1,024 (fixed per-rank batch) | 524,288 | 186,586 | 209,796 | 88.9% |

With 1,024 environments per rank, NexuML scaled 1.77× (88.4% weak
scaling efficiency); RSL-RL scaled 1.76× (88.2%). At fixed global width,
two ranks delivered 91.9% and 94.4% of their respective single-GPU rates.
Rank-zero median collect/update times in the wide two-rank lane were
285/65 ms for NexuML and 262/49 ms for RSL-RL, with 82 and 50 MiB of peak
Torch-reserved CUDA memory per rank. Simulator memory is not included.
Rank-zero pod `eth0` sent/received 2.91/2.90 MiB (NexuML) and
2.80/2.77 MiB (RSL-RL) across each eight-rollout wide run. These counters
include native startup/teardown traffic; they are not isolated NCCL bytes.

The throughput run did not replay the exports. A separate fixed-global
repeat (`nex212-peer-d1c34b82`) evaluated both rank-zero exports in fresh
native processes on 32 held-out seeds. Both learners scored 0/32 at
initialization and after fitting; every episode timed out. Mean terminal
joint error improved from 0.158 to 0.138 rad for NexuML and 0.163 to
0.127 rad for RSL-RL. This short budget does not establish task success.
Replay logs: `/tmp/opencode/nexuml-peer-so101-heldout-Q5Cq8B/`.
The harness writes rank-local diagnostic exports; the production rank-zero
export path is verified separately.
Both Jobs completed and were removed. Reproduce from the repository root
with `bash "$EVIDENCE/run-pods.sh" "$EVIDENCE"`, after copying the benchmark
harness and inputs from `/tmp/opencode/nexuml-peer-so101-live-4iCzNc/` to
a fresh `$EVIDENCE` directory.

A traced fixed-global repeat (`nex212-peer-76b666ce`, NCCL 2.28.9,
`NCCL_DEBUG=TRACE NCCL_DEBUG_SUBSYS=COLL`) measured **2,838,732 bytes**
of logical all-reduce input per NexuML rank (230 calls) versus
**2,755,332 bytes** for RSL-RL (65 calls). Main gradient payload was
64 × 11,083 FP32 elements versus 64 × 10,763; NexuML also synchronized
global advantage moments and small status and log tensors. Counts include
collective startup but not TCP overhead. The trace contains no rollout
buffers. Trace: `/tmp/opencode/nexuml-peer-so101-nccl-smh315/`.

Batching PPO logs into one vector mean cut all-reduces from **230 to 166
per rank** (2,838,604 input bytes), with the 64 gradient buckets and 64
advantage-moment reductions unchanged. Both native pods finished the
matched repeat (`nex212-peer-fcd5402c`). Real CPU/Gloo ranks retained
metric and parameter parity with the single-process minibatch reference.
This traced run measures collective count, not a new throughput gain.
Wheel hashes and trace: `/tmp/opencode/nexuml-peer-so101-metric-vector-XhSw9L/`.

## Additional acceptance at `d8579994`

- Ray Train V2 trained and resumed native Isaac Newton/Warp Cartpole on
  one allocated RTX 4080 SUPER. Fit reached 32 frames and resumed via a
  Ray-staged checkpoint to 48 frames / 48 combined optimizer steps.
  Both jobs owned fresh simulators. This was one CUDA rank, not DDP.
  Full Kit is rejected under Ray Train V2's background training thread
  because the pinned native launcher registers process signal handlers.
  Full Kit's main-thread launch remains available via torchrun.
- The standalone native CUDA snapshot and the Ray-scheduled native CUDA
  snapshot passed using their own processes. The Ray receipt recorded a
  whole GPU assignment and matched digest, frame, batch and result.
  This does not establish simultaneous training and evaluation on
  independently reserved GPUs.
- A CUDA learner and a PhysX GPU Ray collector shared the one local
  physical GPU **only as a transport test**: 32 frames, eight optimizer
  steps, synchronous CPU-staged rollouts and the borrowed Ray runtime
  survived teardown. This is not a separate-GPU or multi-node result.
  After the Ray publication change, all three native checkpoint/resume
  cases passed again (PhysX CPU learner, PhysX CUDA learner, Newton CUDA
  learner). An earlier suite left a `ray::Collector` SIGSEGV core; the
  instrumented repeat showed PhysX context cleanup and no repeat crash in
  the retained worker logs. Do not extend this to full-Kit cluster claims.
  Receipts: `/tmp/opencode/nexuml-native-publication-logs-fv8CQO/`.
- Built and installed both application wheels into a dedicated learner
  environment without Isaac Sim/Lab, MuJoCo/Warp or ROS. TorchRL 0.15.0
  directly trained for 32 frames/eight steps on CUDA; the installed CLI
  exported and replayed eight CPU transitions. The separately tested
  TorchRL 0.14.0 remote rollout profile still needs its lifecycle shim:
  the audited 0.15 source still uses `ray.kill` for collectors and starts
  them with an unlimited budget. No broad dependency upgrade or override.

Receipts: `/tmp/opencode/nexuml-native-ray-ddp-J50Adh/`,
`/tmp/opencode/nexuml-cuda-rollout-transport-baXv4z/`, and
`/tmp/opencode/nexuml-rl-wheel-Zxby1Z/final/`.
The unchanged lock passed `uv lock --check --offline`.

### Direct versus Ray transport on one GPU

Matched Newton/MJWarp Cartpole on the same RTX 4080 SUPER, 16
environments, 512 frames per batch, 4,096 total frames and 64 optimizer
steps. Direct CUDA reached **7,337 warm frames/s**; one Ray CUDA collector
sharing the learner GPU reached **5,632 frames/s** (23% lower). Median
collect/update were 55.2/14.6 ms direct versus 67.9/22.8 ms Ray.
The Ray learner received 41,984 logical TensorDict bytes per rollout and
copied them CPU-to-GPU in a median 0.18 ms; direct CUDA held 33,792 bytes
with no host staging. Each published actor had 5,128 tensor bytes. Learner
Torch-reserved memory peaked at 22 MiB in both lanes; this excludes the
separate actor and object store. These are same-GPU transport costs, not
multi-node, dedicated-GPU or task-success conclusions.

Reproduction and raw phase timings:
`/tmp/opencode/nexuml-newton-ray-transport-profile-UfgtF4/`.

```bash
for mode in direct ray; do
  flock /tmp/opencode/nexuml-decouple-native-gpu.lock \
    env -u RAY_ADDRESS -u RAY_API_SERVER_ADDRESS TMPDIR=/tmp/opencode OMP_NUM_THREADS=1 \
    .venv/bin/python "$EVIDENCE/rollout_timing.py" "$mode" "$OUTPUT/$mode.json"
done
```

### Matched cluster topology profile

`nex212-native-profile-f06ddadd` reused the binary Newton/MJWarp Cartpole
profile with 16 total environments, 512 global frames per batch, 4,096
frames and 64 optimizer steps. Direct and remote used the same RTX 4070
learner; the two-node DDP lane used the same RTX 4000 Ada and RTX 5080
nodes as the two remote collectors.

| Layout | Warm frames/s | Collect/update ms | Logical rollout bytes | Batch transfer ms | Learner CUDA reserved |
| --- | ---: | ---: | ---: | ---: | ---: |
| Direct CUDA | 7,750 | 52.5 / 13.6 | 33,792 on GPU | 0.018, no host staging | 22 MiB |
| Two Ray collectors + CUDA learner | 3,420 | 85.1 / 43.3 | 41,984 through Ray | 0.323 CPU-to-GPU | 22 MiB |
| Two-node co-located DDP | 5,481 | 72.2 / 21.1 | 16,896 per GPU | 0.029, no host staging | 24 MiB per rank |

Warm rates use median batch intervals after the first two batches;
collect/update columns are separate medians. Ray published 5,128 logical
weight bytes per batch to both collectors. These are tensor sizes and
learner allocator peaks, not wire bytes or simulator/object-store peaks.
The learners used matched task and frame geometry, not identical GPU
models across layouts. This is one short systems run, not a learning
quality or speedup claim. [The earlier one-host PhysX profile](ray-rollout-placement.md#matched-one-host-physx-profile-35-slice)
contains GPU sampling, object-store cleanup and episode outcomes for that
profile only. Same-host two-GPU split remains open under 2.2 and 2a.4.

The job succeeded and all four owned collector and DDP actors stopped.
Use the Jobs replay command below with the inputs, scripts and hashes in
`/tmp/opencode/nexuml-ray-newton-topologies-BmMf6B/`.

### SO-101 pick and place

NexuLibrary `experiments/so101_pick_place` (`a57163d`, outcome reporting
`8b2bf05`) uses the upstream red-on-blue stacking task, an actuated jaw,
and the native released-and-settled success condition. This is a separate
experiment from the SO-101 joint-reach throughput benchmark above.

- On one local RTX 4080 SUPER, the 32-environment run checkpointed
  **32,768 frames / 512 Lightning optimizer steps**. The browser displayed
  the training robot in its actual clone cell; the Viser WebSocket delivered
  different positions for `/model/shapes/shape_7` during training.
- Standalone deterministic replay of that checkpoint measured **0/12
  placements**, seeds 81000–81011. All 12 reached the native 120-step
  timeout. Success is the native placement flag, not the return.
- Receipts (checkpoint, screenshot, WebSocket motion and replay log):
  `/tmp/opencode/so101-pick-place-cj4qgyNO/` (`local-camera/`,
  `local-framing.png`, `local-framing-pose.txt`, `eval-labelled.log`).

Two stock Ray GPU workers (node ranks 0 and 1, `10.42.24.52` and
`10.42.9.99`) then trained the same task, 32 simulations per rank. Each
rank optimized its own trajectories; only gradients and scalar metrics
crossed ranks. A standalone GPU evaluated the saved checkpoints:

| Ray Jobs submission | Rollouts | Global frames / Lightning steps | Epoch time¹ | Native held-out placements |
| --- | --- | ---: | ---: | --- |
| `so101-pick-place-cj4qg-fit` | direct, headless | 65,536 / 1,024 | 28 s (~2,341 frames/s) | 0/12, seeds 82000–82011 |
| `so101-pick-place-cj4qg-live1` | one synchronous process per rank, Viser on rank 0 | 131,072 / 2,048 | 40 s (~3,277 frames/s) | 0/12, seeds 83000–83011 |
| `so101-pick-place-cj4qg-full` | same live setup and baseline task | 2,097,152 / 32,768 | 444 s (~4,723 frames/s) | 0/12, seeds 84000–84011 |

¹ Global frames divided by Lightning's rounded epoch timer. These are
different budgets and collection modes, **not** a viewer-overhead
comparison or a matched RSL-RL benchmark. All three checkpoints recorded
`rl_world_size=2`; all evaluation episodes ended at the native limit.
Short-run checkpoint SHA-256 prefixes: `4fc5dba2d6b97aef`, `7e8aca54b5fa6af9`.

The live run used Ray's `py_modules` upload of the candidate framework
over the job-owned locked dependencies. `live1-listeners.txt` records
rank 0 listening on **127.0.0.1:8081** only and rank 1 refusing the
connection. The browser rendered the arm and blocks; a separate socket
received changing `shape_7` transforms from that same training process.
After completion the port refused connections on rank 0 as well. See
`so101-pick-place-cj4qg-live1.{log,png}`, `*-live.txt` and
`eval-ddp-{headless,live1}.log` in the receipt directory above.

The synchronous collector runs the Kit-less simulator on its child main
thread, with a completed CUDA batch fenced before TorchRL IPC. This keeps
Viser's existing signal deadline intact under the Ray Train V2 training
thread. A 16,384-frame local run crossed multiple native resets and shut
down the server. A two-process Gloo regression compared each worker's
behavior log probabilities with the current learner before both updates;
a rank-one publication exception also aborted both ranks and closed their
children. The local CUDA run emitted a PyTorch IPC reference warning at
producer exit; it did not fail training.

**Full baseline.** The 512-batch checkpoint recorded 16,384 Adam steps
for each optimizer. SHA-256:
`c9f8e01f99019b23b140f97bffc269c9829e54f40d5c3176124b2f7afd82701c`.
Replay `ddp-full.ckpt` with `baseline-config/` on `PYTHONPATH`: the task
callback is imported by name, so loading today's task would silently
evaluate different observations and rewards. The 12 native timeouts had
mean return 2.7044. The live `*-full.png` and `*-full-live.txt` record a
browser view and changing transforms, not a successful placement.

**Physical feasibility.** NexuLibrary `297c51d` puts the control point
at the jaw tips and rewards transport only after lifting. On fresh native
physics, `python -m checks.placement` (from the experiment directory)
replays 97 recorded joint commands, verifies a closed-jaw carry, and checks
both the open jaw above blue and the native settled-placement termination.
The original seed-162 measurement just before termination was 6.6 mm XY
error, 46.8 mm height separation and about 1.1 mm/s red-cube speed.
The scripted controller placed **2/10** on seeds 200–209. No body pose
was written by the controller. This check tests physics, not learning.

**Installed path.** An empty prefix installed the generated experiment
lock with `uv sync --locked` using locally available Git objects. Both
installed distributions named `83943ac03dfddcf33cef7a45a5ad72af703dcbb1`.
That prefix passed the physical replay and a one-GPU process-collector
fit (8,192 frames / 128 Lightning steps). The local revision has not been
pushed; this is not a cold public GitHub fetch. Cluster jobs used Ray
`py_modules` for the local revision over the previous locked source
export. Module upload is qualification setup, not a quickstart step.

**Corrected task, no demonstrations.** `so101-pick-place-cj4qg-tcp`
succeeded with four reward terms, 2 ranks, 512 batches, 2,097,152 global
frames and 16,384 steps per optimizer. Epoch 0:09:24 (~3,718 frames/s).
The RTX 4070 (`mt4ww`) served rank 0 on loopback; the RTX 4000 Ada
(`v6hb4`) had no listener. Both refused connections after fit. The first
socket probe timed out, but `tcp-browser-motion.txt` recorded changing
`shape_7` positions in a separate live session with a browser attached.
The corrected checkpoint (`4abc0464443ee8530678cb9073b893b098d4f4a9173233b07d63b75ea9b1cec8`)
still placed **0/12** on seeds 85000–85011, all native timeouts.
`tcp-evaluation-receipt.txt` gives the worker path and optimizer counts.
Use `corrected-run/` for this checkpoint:

```bash
d=/tmp/opencode/so101-pick-place-cj4qgyNO
PYTHONPATH="$d/corrected-run" .venv/bin/python -m nexuml.cli.main evaluate \
  --device cuda:0 --trainer-checkpoint "$d/ddp-tcp.ckpt" \
  -O training.evaluation.episodes=12 -O training.evaluation.seed=85000
```

**Learning diagnostics.** An untimed behavior clone trained on 962
transitions from ten successful demonstrations placed **0/12** on seeds
2000–2011. Of 400 further native demonstrations (3000–3399), 39 lifted
and 31 placed. A scalar-time actor placed **0/48** (4000–4047). An actor
trained on 22,181 approach and transport transitions with harmonic time
features placed **1/64** (4100–4163), then **4/128** on a disjoint,
fixed comparison block (86000–86127). These are deterministic imitation
results *before PPO*. The control commands, intermediate lifts, positive
returns and training fit errors are not counted as learned placements.

**Demonstration-initialized PPO.** `*-warm` found the uploaded actor on
both nodes but failed to open its relative filename from Ray Train's
trial directory. `RAY_CHDIR_TO_TRIAL_DIR=0` kept workers in the submitted
working directory. `*-warm2` then rendered a moving rank-zero rollout,
but failed after one batch with a nonfinite action. It produced no final
checkpoint. A collector shutdown failure also masked the primary fit
exception; NexuML `59acab81` now attaches the cleanup error to the fit
exception and preserves the signal exit status. Cancellation and two-rank
failure tests passed (8 cases).

Centering the expert's fixed jaw changed the grasp offset from +18 mm to
−10 mm along the selected cube axis. Across training starts 5000–5063 and
5100–5355, **214/320** lifted and **141/320** placed. A fresh behavior
clone trained on 23,007 transitions lifted **36/64** and placed **10/64**
on seeds 9000–9063. On a second block (9100–9131) six native successes
also passed independent physical checks: closed-jaw carry above 80 mm,
horizontal travel above 40 mm, then open jaw with red settled atop blue.
There was no scripted action during either evaluation.

The unscaled clone likewise emitted a nonfinite action after its first
PPO batch (`*-centered`); it produced no final checkpoint.
Its binary-jaw logit had median absolute value 35.8 and saturated float32
`tanh` on 95.7% of recorded states. The upstream actuator closes only for
a negative command. Multiplying the final jaw-location row and bias by
`2 / (sum(abs(row)) + abs(bias))` preserved its sign and bounded the
pre-squash mean within ±2 (hidden features are tanh). No change to the
actor's other outputs, action validator, or PPO loss. The scaled actor
completed 16,384 CUDA frames, four batches and 256 Lightning optimizer
steps locally with finite parameters.

NexuLibrary `e453acd` ships the scaled imitation actor
(`c8fb58de9b186bae14649e14f133bdc781ec8d3656471738c2d4030c1bc5e47d`)
as the starting point for PPO. The six actor tensors load strictly; the
critic and optimizers start fresh. The training data were the 320 expert
attempts above (`centered/attempts.pt`, SHA-256
`ae0e01f20241f02dec29a723cb4ee6bfa68ffeacaeead2e4ee4372b0a7117b8a`).
Behavior cloning used whole successful trajectories and at most the first
52 steps of failures; the binary jaw was trained on command sign. No
demonstrations enter the on-policy updates.

The shipped files passed `python -m checks.placement` in a fresh prefix
installed by `uv sync --locked --offline` from the local package/Git
cache. It runs the recorded commands on seed 162, then lets the actor
control seed 9104 from observations. Both carried the red cube at the
jaw tips and released it on blue. In the independent initial-policy
evaluation (9000–9063), **10/64** placed and **54/64** reached the native
time limit; mean return **12.69**. The physical audit on 9100–9131
confirmed **6/32** placements. Neither is a post-PPO result.

**Two-node fit of the shipped actor.** `so101-pick-place-cj4qg-scaled`
completed 64 batches of 4,096 global frames (**262,144** total) in a
rounded 87 s training epoch (~3,013 frames/s, excluding startup).
The saved checkpoint reported world size 2, 4,096 Lightning steps,
and 2,048 Adam steps in each optimizer. All six actor tensors changed;
model tensors and both optimizer states were finite. Rank 0 alone
reported the checkpoint; rank 1 reported the same final counts.
The scene and actor files match `e453acd`; Ray used the same candidate
framework upload as `*-centered`, not the later cleanup fix.

The browser rendered the SO-101 and blocks; changing `shape_7` positions
arrived from rank 0 (`tjlhs`), which listened on `127.0.0.1:8081`.
Rank 1 (`n5zkc`) had no listener. Both refused connections after the
job succeeded. See `*-scaled.png`, `*-scaled-live.txt`,
`*-scaled-listeners.txt` and `scaled-closed.txt`.

The worker checkpoint is
`/mnt/data/nexuml-runs/so101-pick-place-20261129T221106Z-5b24bfe8/checkpoint_2026-11-29_14-18-42.912532/checkpoint.ckpt`;
the local copy `ddp-scaled.ckpt` has SHA-256
`b8f635203d8617a6c6ce5b44dddae026a179ebb4c2ec1a63613562f338a8aa83`.
From the NexuML checkout, replay it with the shipped task on the import path:

```bash
d=/tmp/opencode/so101-pick-place-cj4qgyNO
PYTHONPATH=/workspaces/NexuLibrary/experiments/so101_pick_place \
  .venv/bin/nexuml evaluate --device cuda:0 --trainer-checkpoint "$d/ddp-scaled.ckpt" \
  -O training.evaluation.episodes=64 -O training.evaluation.seed=9000
```

| Deterministic native replay, seeds 9000–9063 | Placements | Native time limits | Mean return |
| --- | ---: | ---: | ---: |
| Shipped imitation actor, before PPO | 10/64 | 54 | 12.69 |
| Final two-rank PPO checkpoint | 33/64 | 31 | 38.27 |

On the separate physical audit (9100–9131), the verified count rose from
**6/32 to 16/32**. Three seeds succeeded for both actors; 13 gained a
placement and three lost one. Two additional post-PPO native successes
did not meet the audit's 20 mm XY limit on the last pre-termination
observation and are excluded from 16. For seed 9101, the learned actor
carried red 77.5 mm horizontally with the jaw closed and released it
13.6 mm from blue's center, 47.8 mm above it, with jaw angle 1.50 rad.
The 96-step trace is `ddp-scaled.trace.json`. The exported and reloaded
`post-ppo-policy/` passed the shipped fingertip/carry/release check on
this seed as well. See `scaled-evaluation-receipt.txt`,
`scaled-trained-physical.log` and `scaled-export-placement.log`. This
demonstrates improvement for one training run on these simulated starts;
it is not a multi-training-seed reliability or hardware result.

## Visual and memory-pressure probes

Native headless sensor and terminal-pixel oracles passed (**3 tests**).
Separately, the public CLI trained the 32×32 native RGB Cartpole policy
and critic on one GPU for 128 frames and eight optimizer steps, and loaded
the resulting export. This proves the image-input fit path, not learning
quality. The split learner and split inference cases skipped for lack of a
second GPU. Log: `/tmp/opencode/nexuml-rgb-ppo-public/`.
The separate synthetic RGB probe ran a small convolutional actor, same-GPU
inference and GPU Adam with exact publication of the modified weights.
At `256×3×64×64` and `2048×3×128×128`, uint8 rollout storage was 3 and
96 MiB; each replica and the learner gradients used 1,928 bytes apiece
and Adam state used 3,872 bytes. Peak additional CUDA allocation during
the first inference/update was 9.9/12.4 MiB and 44/68.1 MiB, respectively.
These are cold phase timings and allocator peaks, not VLA throughput
or an estimate of engine/renderer memory. Split native image-policy
learning and 2-GPU transfer/latency evidence are still unqualified.

```bash
NEXUML_RUN_SIMULATOR_TESTS=1 TMPDIR=/tmp/opencode OMP_NUM_THREADS=1 \
  .venv/bin/python -m pytest -q tests/core/test_isaaclab_integration.py \
  -k native_ppo_placement
.venv/bin/python tests/fixtures/visual_rollout_pressure.py --frames 2048 --side 128 --batch 64
.venv/bin/python tests/fixtures/visual_rollout_pressure.py --frames 2048 --side 128 \
  --batch 64 --channels 128
# On a compatible two-GPU host, re-run the same workload with explicit roles:
.venv/bin/python tests/fixtures/visual_rollout_pressure.py --frames 2048 --side 128 \
  --batch 64 --simulation cuda:0 --inference cuda:0 --learner cuda:1
.venv/bin/python tests/fixtures/visual_rollout_pressure.py --frames 2048 --side 128 \
  --batch 64 --simulation cuda:0 --inference cuda:1 --learner cuda:1
```

The native split cases in this test use the state-only PhysX reference.
The native RGB reference is Newton and remains co-located by provider
validation; the separate synthetic RGB fixture exercises explicit devices
without asserting native camera qualification.

The placement test checks actual rollout leaves before and after the
learner transfer, exact field values on split transfers, collector and
critic devices, and current policy weights and behavior log likelihood
on both batches. The exported frame count and collector teardown are
checked as well. The enhanced test passed for co-located native RGB and
PhysX; its two split cases skipped on one visible GPU. Logs:
`/tmp/opencode/nexuml-native-split-oracle/`.

A separate six-transition synthetic RGB TensorDict now checks TorchRL
GAE after transfer to the configured learner, before flattening.
The oracle distinguishes true termination from timeout bootstrapping and
pre-reset pixels from the next episode. It passed on CPU and `cuda:0`;
the 96 MiB pressure run still measured 68.1 MiB peak additional update
allocation, with all phases recorded in
`/tmp/opencode/nexuml-visual-gae-6GLgAQ/visual-pressure.json`.
The separate real CUDA/Ray worker regressions passed (2 tests), including
CPU collection and a native Newton GPU worker. Neither is a same-host
split GPU receipt. Logs: `/tmp/opencode/nexuml-split-regressions-Q1V7wj/`.

Follow-up native placement oracle (§2.2): the PhysX case ends one real
episode by leaving the track and another by timeout. It checks actual
native/exported frames, terminal vs reset observations on the learner,
and both GAE batches against a backward recurrence and a fresh critic
evaluation of the ending observations. Two co-located cases passed;
both split cases skipped. Admission negatives passed (84 tests). The
local RTX 4080 SUPER and active Ray GPU worker each expose one GPU; the
only multi-GPU Kubernetes node in the inventory has V100s and driver
535.247.01, incompatible with the pinned CUDA 13 stack. No suitable
same-host allocation was available. Inventory, commands and results:
`/tmp/opencode/nex-212-task22.7cmdBm/` and
`/tmp/opencode/nexuml-task22-integration-uZDg7O/`.

Follow-up synthetic visual placement (§2a.4): checked all bytes of the
patterned RGB batch and inference parity across two weight publications.
The JSON reports logical payloads separately from payloads crossing
CUDA devices, per-phase timings and allocated/reserved peaks, and labels
peer capability separately from the actual transfer route.
On one RTX 4080 SUPER, 16- and 128-channel runs each stored 96 MiB of RGB
with zero cross-device payload; second-pass update peaks above baseline
were 60.0 and 384.1 MiB. The 32,768-channel small-image case used
3,932,168 bytes per model replica and 7,864,352 bytes of Adam state.
Oversized or unsupported placements reject before allocating the model;
native Newton RGB split, native Isaac FSDP and mixed-precision RL DDP
remain unsupported. No native split visual, PEFT or VLA claim.
Receipts: `/tmp/opencode/nex212-visual-pressure-VkjDMm/`.

Raw measurements: `/tmp/opencode/nexuml-visual-pressure-0plGFI/`.

```bash
export TMPDIR=/tmp/opencode OMP_NUM_THREADS=1 RAY_TRAIN_V2_ENABLED=1
mkdir -p "$EVIDENCE"
# Requires one GPU and 140 MiB of free Ray object-store capacity per command.
flock /tmp/opencode/nexuml-decouple-native-gpu.lock \
  .venv/bin/python tests/fixtures/rl_ddp_worker.py "$EVIDENCE" ray-native
NEXUML_RUN_SIMULATOR_TESTS=1 NEXUML_TEST_RAY_NATIVE_SNAPSHOT=1 \
  flock /tmp/opencode/nexuml-decouple-native-gpu.lock .venv/bin/python -m pytest \
  -q tests/core/test_isaaclab_integration.py -k snapshot_evaluator
```

## Same-host split PPO on main-gpu-01

**§2.2 passed.** `default/nex212-pair-kit-s2` ran the five
`native_ppo_placement` tests at `e8803f4bd45203417b41a52680316be4243b8691`
(5 passed in 222.79 s). Each PhysX layout ran 128 native and exported
frames, two 64-frame rollouts, eight optimizer steps and a fresh native
process. The oracle forced both a track-limit termination and an
independent timeout, distinguished the final state from the reset state,
checked GAE against an independent recurrence and ending-state critic
value, and compared the batch leaves and published weights bit-for-bit.
Both behavior likelihoods matched the current actor within the fixture's
tolerance. The collector shut down and each PhysX context cleared.

The Job used `nvcr.io/nvidia/isaac-sim:6.2.0` at digest
`sha256:bcb96e0b87c28ad446a2a6a2f0fdb7d82b9867f18b96a94c796912c61f07337f`
and installed the workspace's `isaac-image` group with
`uv sync --locked --no-build --no-install-workspace`; only the two
workspace distributions were built. Lock SHA-256:
`792ba905b0292e634cb58e6f9c8c48dc50003e8d88ca68b9f96abd8dc7f493fe`.
CPython 3.12.14, Isaac Lab 3.0.0, Torch 2.11.0+cu130, TorchRL 0.14.0,
TensorDict 0.14.2, Lightning 2.6.5, Newton 1.6.1 and Warp 1.17.0.
The image supplied Kit; the registry Isaac Sim Python extra was not installed.
The actual `default/nex212-pair-harbor-s1` image pull timed out before it
could resolve the pinned Harbor manifest; NGC worked without a pull secret.

One container saw both RTX 5060 Ti GPUs (16,311 MiB each, driver 620.70.06,
compute 12.0, PCIe topology `PHB`). CUDA ordinals 0 and 1 mapped to
`GPU-58b0088d-5e5f-bbcf-af6d-6f324ef171d1` at `01:00.0` and
`GPU-307c9a8a-0bd6-d87d-9a5e-fda85d9041b5` at `03:00.0`. CUDA reported
no peer access in either direction. Both 64 MiB `.to()` copies matched
every value; CUPTI reported DtoH and HtoD, 64 MiB per leg. Fenced wall
medians over six warm copies were 2.956 and 2.980 ms (22.70 and 22.52 GB/s).
The application kept simulation, inference, rollouts and optimizers on
their declared GPUs; host staging was in the CUDA transfer.

Matched benchmark in `default/nex212-pair-profile-s3`: native
`Isaac-Cartpole` with `isaacsim_physx`, seed 0, 64 worlds, 16 ticks/batch,
eight batches, one PPO epoch and two minibatches per batch. Each layout
finished 8,192 native frames and 32 optimizer steps. Discarding the first
two batches, the rate uses the median of summed phase durations:

| Inference / learner (simulation and storage `cuda:0`) | Warm frames/s | Median collect / batch copy / update / publication (ms) | Cross-GPU logical bytes: batch / weights |
| --- | ---: | --- | --- |
| `cuda:0` / `cuda:0` | 12,034 | 76.228 / 0.012 / 8.847 / — | 0 / 0 |
| `cuda:0` / `cuda:1` | 12,622 | 70.662 / 0.288 / 9.763 / 0.630 | 67,584 / 18,440 |
| `cuda:1` / `cuda:1` | 11,930 | 77.273 / 0.253 / 8.692 / — | 67,584 / 0 |

Split inference also includes per-step device transfers in collection time.
Training losses were finite; the layouts ended 65/54/59 track-limit
episodes in this short run. The dedicated 128-frame oracle supplies the
timeout evidence. This single-seed benchmark measures placement overhead.
`nex212-pair-kit-s2` exited zero in the container; its workstation log
wrapper failed after the suite completed. `nex212-pair-profile-s3` emitted
all three valid state receipts and cleared every native context before its
subsequent visual setup failed because the upstream container lacked Git.
Both Jobs and their pods were removed. The independent Newton RGB test
uses the candidate source directly instead of patching in the image.

Workstation receipts: `/tmp/opencode/nex212-main-gpu-pair-sI27Ti/`.
`nex212-pair-kit-s2.log` SHA-256:
`8c7e9d2df4841c0b1b966a536d0cbd218fdec74c9eedc388879ed770a0df920b`.
`nex212-pair-profile-s3.log` SHA-256:
`eeac710ff691aa4a48bbc34ef6162f468547e601be406527aa129482d7fc7360`.

### Native visual PPO and memory pressure

`default/nex212-pair-final-s4` completed on `main-gpu-01` with exit 0.
Its checked input archive SHA-256 was
`f1f6e4507d2aa0fd40be66786b7752fb3c38d1a9148338164a4fe1585d16b554`
at candidate `4380eb505032db5c24b86e04d4b3cb3cfab62c2b`. The exercised
application, tests, manifests and lock match commit
`32a0ad83c1868cf61037a4c037fb8b41227c89a4`. The same upstream image
reported bundled version `6.2.0-rc.14+release.52805.02189a84.gl`.
The image, dependency lock, devices and driver match the state proof above.
The installed workspace wheel SHA-256 values were
`782a7a1d78cac01bb911832e916edcb45c45aa063e928edc3507fb39003e4eb8`
for `nexuml` and
`8f78aed8302e32425e37c26968faf14177e70a9c79d0bf8f58e3333e4f23fcdf`
for `nexuml-library`.

The existing RGB Cartpole recipe uses the Lab camera scene with Newton/MJWarp
and the native Newton renderer. Each world produces one 32×32 RGB frame per
60 Hz control tick; the GPU runtime builds two normalized FP32 CHW history
frames. Camera geometry SHA-256:
`e096e71095db08a90719aeedd2a81d379e3d125245f99b74d545b93bd69fdad5`.
Split admission now includes single-agent Newton/MJWarp with a direct
collector, explicit CUDA roles, FP32 and per-batch publication. Split
process/Ray placement, grouped/Arena tasks, and OvPhysX are outside this
receipt. The focused negative tests reject unsupported native split
topologies, stale publication, mixed split precision, FSDP and mixed-precision
RL DDP before constructing the native environment. No PEFT, frozen-backbone
optimization, sharded checkpoint/export or VLA objective is qualified.

The existing native suite passed **7 tests**, including co-located RGB
(symmetric and asymmetric critics), split learner and split inference,
plus all three PhysX placements. Each native test finished **128 frames,
two batches and eight optimizer steps** and reloaded its export at frame
128. In both RGB split profiles the learner batch preserved every stored
leaf bit-for-bit. The native terminal RGB histories matched the learner's
ending histories before reset. Truncation bootstrapped from the ending
critic observation; GAE and value targets matched the independent reference.
Both batches used exact current actor weights and reproduced the behavior
likelihood. All configurations released their collectors and native contexts.
The final focused software suite passed **127 tests**.

Matched visual benchmark: seed 0, four worlds, 16 ticks/batch, one PPO
epoch and two minibatches per batch. Eight batches yielded **512 frames
and 32 optimizer steps** per layout. Each recorded 128 native timeouts and
no track-limit terminations. Rates use the median summed phase time after
the first two batches. Memory values are peak Torch allocations and
maximum sampled device-wide usage, in MiB, grouped by CUDA ordinal:

| Inference / learner (simulation and storage `cuda:0`) | Warm frames/s | Median collect / batch copy / update / publication (ms) | Torch peak / sampled device use, GPU 0; GPU 1 |
| --- | ---: | --- | --- |
| `cuda:0` / `cuda:0` | 1,094 | 51.547 / 0.008 / 6.969 / — | 41.91 / 313; — |
| `cuda:0` / `cuda:1` | 1,085 | 50.734 / 0.459 / 7.379 / 0.410 | 18.82 / 275; 39.14 / 235 |
| `cuda:1` / `cuda:1` | 959 | 58.231 / 0.455 / 7.725 / — | 8.94 / 263; 38.39 / 235 |

Each visual batch stored 3,147,904 logical bytes, of which 3,145,728
were processed RGB. The four raw frames used 12,288 bytes per tick.
The actor replica used 786,824 bytes, critic 1,590,020 bytes and Adam
moment tensors 4,753,688 bytes; moments stayed on the learner GPU.
In both split profiles the CUPTI batch trace recorded 3,147,904 bytes
for each staging leg. Split learner also staged each 786,824-byte
actor publication; split inference shared the learner actor and traced
1,574,528 bytes to inference and 2,048 back to simulation during a
64-frame collection. There were minor host copies for native bookkeeping,
but no CPU policy inference, optimizer compute or model offload.
The state-only repeat at this revision yielded 13,634 / 13,335 / 11,545
warm frames/s on the same pair; this is a placement comparison, with
variation between runs, not a speedup or learning-quality claim.

The separate synthetic FP32 CNN pressure fixture ran all three layouts
with 2,048 128×128 RGB frames, batch 64 and 128 channels. It compared
every transferred pixel, both policy publications and a termination vs.
timeout GAE oracle. It used 96 MiB RGB storage, 15,368-byte replicas,
30,752 bytes of Adam state, a 12 MiB normalized input and a 124.03 MiB
convolution output. Placing inference on GPU 1 reduced the maximum
allocated CUDA memory on GPU 0 from 365.20 to 96.00 MiB in the warm
forward phase while GPU 1 held 281.14 MiB. The warm split-inference
input, action return and learner copy moved 3,145,728 / 512 / 100,663,296
logical bytes in 0.396 / 0.051 / 4.457 ms; the update used 5.431 ms and
peaked at 501.16 MiB on GPU 1. The 16-channel repeat reached 176.65 MiB
on the learner, and the 32,768-channel 16×16 case used 3,932,168 bytes
per model replica with 7,864,352 bytes of Adam state. Asking for an
oversized working set or a CPU role failed admission with an actionable
diagnostic before model allocation.

**§2a.4 passed.** In `default/nex212-pair-headroom-s6`, the same image and
committed source compared two inference placements with a real
12,673,587,610-byte reservation on GPU 0. GPU 0 had 3,834,511,360 free
bytes. Admission rejected inference on that GPU: its 1,166,340,104-byte
estimated working set exceeded the fixture's 25% free-VRAM budget.
With the same 512-channel CNN, images, minibatch and reservation, placing inference
with learning on GPU 1 passed both iterations and their parity checks.
The warm 96 MiB batch transfer took 4.447 ms, forward took 9.401 ms, and
the update took 20.566 ms with a 1,696,197,120-byte allocation peak on
GPU 1. GPU 0 recovered 12,675,186,688 free bytes after the reservation
and cache were released. The selection used the fixture's conservative
admission budget; it did not attempt a real OOM. An earlier bootstrap,
`nex212-pair-headroom-s5`, failed before GPU pressure because it did not
load the upstream image's Python environment. The retry loaded the
vendor environment and added no packages.

See [raw receipts and replay inputs](same-host-placement-receipts.tar.gz).
Archive SHA-256: `8e91e58d67a7f9716c8959cb5a27085eb5281c128882e52306c6b2a141ecc040`.
`nex212-pair-final-s4.log` and `headroom/nex212-pair-headroom-s6.log` SHA-256:
`6642bb70812bcb38eebd15f65a96d52f45b7656406da7bad5b7dabee355c7d0e`
and `f7b342a6c4fe821367f7cc5646b3d5909f0dfc8b881c0fd986ae148d1950f648`.
Both Jobs completed with exit 0. A subsequent exact-name API check found
none of the eight owned Jobs or their pods. The archived replay commands
accept fresh Job names and use the matching committed source:

```bash
NEX212_SOURCE_REVISION=32a0ad83c1868cf61037a4c037fb8b41227c89a4 \
  bash "$RECEIPTS/run-job.sh" "$FRESH_JOB_NAME" kit
NEX212_SOURCE_REVISION=32a0ad83c1868cf61037a4c037fb8b41227c89a4 \
  bash "$RECEIPTS/headroom/run-job.sh" "$FRESH_HEADROOM_JOB_NAME" kit-pressure
```

## Pending acceptance and reproduction

| Task | Software status | Live status |
| --- | --- | --- |
| 2.2 | Explicit GPU roles, validation, and TorchRL device transfers implemented | [Pass for same-host PhysX with measured CUDA staging](#same-host-split-ppo-on-main-gpu-01) |
| 2a.2–2a.3 | NCCL preflight and matched benchmark runnable | Two-node fit/resume, strong/weak scaling, fixed-global held-out outcomes and NCCL payloads measured; same-host peer still unqualified |
| 2a.4 | RGB terminal/GAE, policy publication, and split-admission regressions | [Pass for same-host Newton/MJWarp RGB and measured GPU memory pressure](#native-visual-ppo-and-memory-pressure); large models remain outside this reference |
| 3.4–3.5 | Actor admission, CUDA learner, published weights and native checkpoint/recovery proven with local resources | Three-node fit, export and resume passed with a simulator-free GPU learner; matched direct, remote and two-node DDP rates measured. Grouped Ray rollout unsupported |
| 4.4 | Rank-zero snapshots, separate process/Ray GPU evaluation and bounded cancellation | Native Kit-less PPO and separate-node GPU snapshot evaluation overlapped; final snapshot drained |
| 4a.1, 4a.4, 4a.6 | Typed viewer selection, restricted native Kit toolbar, endpoint admission, native headless RGB and selected-rank/collector Viser routing tested | Two-node Viser attach, disconnect and cancel passed. NVIDIA client decoded and displayed moving Cartpole policy playback via private NetBird. Socket release passed in separate runs. Forwarded Windows X11 remains unqualified. |
| 6.3 | One workspace lock pins official Isaac packages; existing opt-in GPU CI covers a simulator-free learner and the prepared Kit image | Fresh pod passed Newton fit/resume and headless PhysX playback in one environment. Upstream metadata conflicts remain; this does not qualify graphics or new stock-Ray placements. |
| 1b, 6.2a | Existing simulator-only SDK and ROS 2 adapter retained; bounded live Isaac Sim bridge fixture | Live motion, watchdog hold, cleanup and capture passed. Both learning comparisons ran; the mixed candidate did not beat the comparable all-imitation baseline. |

### Simulated ROS 2 bridge and common-objective learning

**§1b.2 protocol (before mixed fits):** use one seeded bounded Gaussian
actor, with the same named observations and absolute joint commands in
radians at 5 Hz. Use two independent native Isaac PPO clients and one
CPU MuJoCo PPO client (512 fresh frames and eight minibatch updates
each, with separate actor and critic optimizer steps), plus offline behavior
cloning by bounded Gaussian negative log likelihood on bridge data (eight
optimizer steps, batch size four). Refit all-BC baselines from the same actor with
episode-disjoint splits. Compare equal-client and equal-lane weights,
native-only equal-lane, and every local-only update; do not compare
PPO frame counts to unique or consumed BC windows.

The functional gate is native signed-action/reset proof, exact base and
shared-role parity, validated nonzero finite updates, frozen state
unchanged, reload and held-out results. Compare update norms and pairwise
cosines (negative means disagreement). Primary outcome: mean per-step
joint tracking error on paired held-out native resets; report goal
attainment separately (error at most 0.05 rad). Report demonstrated-action
MSE separately on the three recorded test splits; it is not bridge
closed-loop performance. A mixed candidate is favorable in this smoke
test only if worst native tracking error improves by at least 5% over
both same-weight all-BC and native-only PPO and neither native lane
regresses by more than 5%. Report the local-only comparisons regardless.
Single-base, fixed-goal results do not authorize promotion.

The fixture uses the existing Isaac direct task and Gymnasium runtime
interfaces, the normal TorchRL/Lightning PPO and supervised SDK paths,
and fresh native processes for every independent fit/evaluation. The
offline job only trains pipeline parameters: the adapter's immutable
bounds remain owned by the complete actor. The run rejects underspecified
or incomplete bridge recordings rather than repairing them. The original comparison
commands are in `git show 6efa5b81:scripts/isaaclab/README.md`; the bridge
recorder is now `tests/fixtures/run_ros2_sil.sh`.

**§6.2a passed** on `nex212-sil-accept-d0nwhd` (RTX 4090, driver
580.126.20, Isaac Sim 6.2, bundled Jazzy). The existing NexuML adapter
completed four simulated reaches, recording 27 transitions with
advancing bridge clock and joint-state timestamps. The final command
was followed by the fixture's watchdog hold at 8.283 s. The arm
settled at `[0.4992, -0.4992]` rad within limits with velocity below
0.05 rad/s. Both processes exited, and the pod was removed. No hardware
or `ros2_control` qualification is implied. Receipt and exact pod
invocations: `/tmp/opencode/nexuml-isaac-sil-record-D0nwHd/`.
`episodes.json` SHA-256:
`05604c668ce23f039a76c373cd08d736bfe410345d1c9c0fa29d493a45e6702d`.

**§1b.1 passed** using the same actor base with two native Isaac clients
on disjoint training episodes, one CPU MuJoCo client and one bridge
client. All four SDK fits ran eight optimizer steps per round. The
equal-lane candidate was saved, reloaded and used as the exact base
for all second-round fits. Held-out demonstrated-action mean squared
error (rad², lower is better):

| Candidate | Isaac | MuJoCo | ROS 2 | Worst |
| --- | ---: | ---: | ---: | ---: |
| Untrained base | 0.17195 | 0.17318 | 0.16031 | 0.17318 |
| Best local-only by worst lane (MuJoCo) | 0.03253 | 0.03251 | 0.03175 | 0.03253 |
| Equal-client | 0.03415 | 0.03410 | 0.03335 | 0.03415 |
| Equal-lane | 0.03387 | 0.03382 | 0.03307 | 0.03387 |
| Native-simulator-only | 0.03373 | 0.03369 | 0.03294 | 0.03373 |

This is offline action prediction on separate recorded test episodes
at a fixed target, not closed-loop policy quality or physical transfer.
Including bridge data did not beat the native-only baseline in this
small test. All local-only and both-round results are in
`/tmp/opencode/nexuml-sil-common-A3SqCd/run/report.json`; the driver and
native capture scripts are under `/tmp/opencode/nexuml-isaac-sil-PvOcGn/`.

**§1b.2 fit receipts:** RTX 4080 SUPER/driver 610.43.03, Isaac Lab 3.0.0
with native PhysX, MuJoCo 3.12.0 on CPU, Torch 2.11.0+cu130 and TorchRL
0.14.0. Both native tasks passed signed commands and recorded four
successful reaches. All PPO clients started from actor SHA-256
`9da4d7e66908a3dab1e59caed5926a7e043fd2729944f4949638422ab2c9257c`.
Each completed 512 frames, 8 minibatches and 16 optimizer steps; completed
episodes were 24/25/26 (Isaac seed 31, Isaac seed 32, MuJoCo seed 31).
The BC fits used 3/4/7/12 unique training windows on those three client
partitions and bridge seed 31, respectively, consuming 24/32/28/32
windows over eight optimizer steps each. All updates changed only four
shared parameter tensors; the two action-bound buffers were unchanged.

Weights in that client order: equal client `(1/4, 1/4, 1/4, 1/4)`;
equal lane `(1/6, 1/6, 1/3, 1/3)`; native-only `(1/4, 1/4, 1/2, 0)`.
PPO delta L2 norms were 0.01476–0.01623 versus 0.78770 for bridge BC.
Mixed pairwise cosines ranged from −0.006 (Isaac seed 32 vs bridge BC) to
0.551; all-BC cosines were 0.858–0.989. The update magnitudes mean that
equal weights are not equal influence. This is not gradient conflict
measurement or a recommendation to normalize production updates.

Data, actors, manifests and per-fit receipts are in
`/tmp/opencode/nexuml-sil-mixed-NeLcZQ/`. `comparison.json` SHA-256:
`a1e532ec0aa7439f5889bd54a7d7e2463d187d268557895c4ae1ffd0115610cd`.
The recorder accepted the actual bridge artifact and rejected negative
controls for reversed joint order, incomplete episodes and non-simulation
data.
Focused regressions: **238 passed, 16 skipped** for local fit, PPO, ROS,
Isaac preflight and evaluation; **81 passed, one deselected** for visual
placement admission, Isaac definitions and DDP tests. These software runs
do not substitute for the two same-host GPU acceptance gates.

**§1b.2 comparison completed; no mixed candidate preferred.** The existing
evaluator reloaded 15 candidates and completed 240 native episodes: eight
starts (seeds 211–218, up to 20 steps) for every candidate on each engine.
Recorded action errors below use only episode 3 from each lane and are
not closed-loop returns or a measurement of live bridge policy quality.

| Candidate | Isaac tracking error, rad | MuJoCo tracking error, rad | Worst native, rad | Recorded action MSE (Isaac / MuJoCo / ROS 2), rad² |
| --- | ---: | ---: | ---: | --- |
| Untrained base | 0.4365 | 0.4359 | 0.4365 | 0.03828 / 0.03823 / 0.05004 |
| All BC, equal-client | 0.1743 | 0.1740 | 0.1743 | 0.02601 / 0.02590 / 0.01380 |
| All BC, equal-lane | 0.1648 | 0.1645 | 0.1648 | 0.02776 / 0.02764 / 0.01482 |
| Native-only BC | 0.2002 | 0.2000 | 0.2002 | 0.02227 / 0.02220 / 0.01255 |
| Bridge BC alone (best local native tracking) | 0.1047 | 0.1037 | 0.1047 | 0.04429 / 0.04405 / 0.02567 |
| Native-only PPO | 0.4251 | 0.4245 | 0.4251 | 0.03683 / 0.03677 / 0.04782 |
| Mixed, equal-client | 0.3466 | 0.3460 | 0.3466 | 0.02787 / 0.02779 / 0.02719 |
| Mixed, equal-lane | 0.3197 | 0.3191 | 0.3197 | 0.02649 / 0.02640 / 0.02266 |

Equal-lane mixing reduced worst native error 24.8% vs native-only PPO
but was 94.0% worse than same-weight all-BC. Both mixed candidates
missed the predeclared criterion. Bridge BC alone reached the goal twice
in Isaac and three times in MuJoCo; all other distinct candidates reached
it zero times. The offline metric ranked them differently. Do not infer
general objective compatibility, a converged PPO policy, or physical
transfer from this single-base smoke test. No candidate was promoted.
The full aggregate, including every local baseline, is `held-out-summary.json`
in the same receipt directory, SHA-256
`a3674847fa5229def3d03562657b285d04b01003cf2fe18bb78fcc2cd11db978`.

**Historical SIL preflight (scope revised in `119483e6`):** in the cached prepared Isaac
Sim 6.2 image, a GPU container with no external network started the Jazzy
RMW, message bindings and native `isaacsim.ros2.bridge` 5.1.4. The desktop
experience also started Kit and authored the two-joint stage but stalled on
`SimulationApp.update()` after timeline play, before controller admission.
The standalone `SimulationApp` with the Lab no-viewport experience
stalled earlier, in `_update_without_ready` during initialization.
These are launch failures, not missing hardware or ROS data. The same
two-joint stage advanced four ticks (0.0667 s) and exited with the bridge
off. With the bridge on, the update stalled with or without a clock graph,
before any NexuML node connected. No command receipt or bridge episodes
were emitted. This isolates the stall to that bridge-enabled launch path,
not the arm asset or the NexuML ROS adapter.

The reduced clock scene also passed on a separate RTX 4090 cluster pod
(driver 580.126.20) with the prepared image. Locally, launching Kit's
native event loop advanced the same 4 ticks with ROS enabled, unlike
the synchronous Python launcher. These are playback receipts only:
neither proves command/feedback, timeout/hold, or recorded episodes.
The first full cluster attempt also initialized the native controller
manager and received its ROS service endpoint. The client's initial
`load_controller` request expired while Kit's main thread was preloading
MDL materials; the manager logged the request after the client deadline.
That is not a controller rejection. The native event loop and a 45-second
wait still timed out during `load_controller` in the second run. The next
fixture uses the bridge's native clock, joint-state publisher and generic
`JointTrajectory` subscriber directly, with a bounded simulated drive and
hold-on-timeout. It does not claim to qualify the separate `ros2_control`
controller-manager integration.
With the default bridge context, the live graph initialized the arm
and joint-state publisher but the external ROS node did not establish
clock and command readiness within 10 seconds. An explicit graph context
bound to the isolated ROS domain and endpoint diagnostics distinguish
discovery from a missing/paused simulation clock: the external client
discovered `/clock`, joint states and one command subscriber, but its
simulation clock remained zero. This is no longer an endpoint-discovery
failure. The next probe compares raw wire samples with the Kit clock
source. Kit logged a nonzero, advancing source (`0.25` to `3.2` s);
the external node counted one `/clock` publisher but received no raw
`Clock` message during its bounded wait. Discovery alone is not data
flow. A per-job UDP-only DDS diagnostic reproduced the zero clock with
matched endpoints. Only the first Kit clock checkpoint printed; that
does not establish that Kit kept advancing during the wait. The next
run excludes unused material search paths from the headless fixture,
isolating the MDL preload observed in the full-job traceback. No
cluster network or editor configuration changed. Excluding material
search paths alone still left the late-started client without a clock.
Starting a lightweight ROS listener **before** Kit on RTX 4090 passed:
39 `/clock` samples and 39 joint-state samples with matching timestamps
from 0.3667 to 1.0 s, plus four independent ROS heartbeats. Both owned
processes exited. The receipt is in
`/tmp/opencode/nexuml-isaac-sil-graph-cG4baS/cluster.log`. This proves
live feedback, not action acceptance or watchdog hold. The full fixture
now starts its recorder before Kit as well. The graph-driven arm run
received and decoded the adapter's initial zero-pose trajectory, logged
a simulated watchdog hold at 3.833 s, and closed its ROS resources.
The recorder timed out before receiving joint feedback at the next
required boundary (last sample 4.050 s, required 4.083 s). The launcher
forced Kit shutdown after its deadline. No complete motion/episode
receipt yet. Full-run diagnostics:
`/tmp/opencode/nexuml-isaac-sil-record-D0nwHd/graph-drive.log`.
On the next RTX 4090 run, six NexuML steps moved the arm from its reset
pose to `[0.4986, -0.4986]` rad for the `[0.5, -0.5]` target and ended
one episode successfully. Clock and feedback froze during the following
episode at 3.800 s, short of the required 3.950 s boundary; the process
needed forced cleanup and the complete recording was not published.
This is a command/response receipt, not a completed §6.2a recording or
shutdown pass. Log:
`/tmp/opencode/nexuml-isaac-sil-record-D0nwHd/first-episode.log`.
Loading only the maintained ROS graph-node extension again reached the
target in episode one. The next reset returned fresh feedback before
the arm had settled; the fixture now waits for the measured zero-pose
tolerance instead of treating a reset acknowledgement as arrival.
This changes the simulation fixture only, not transport timing or limits.
The settled-reset run preserved six transitions from one successful
episode plus one transition from the next before the clock stopped.
`settled-reset-partial.json` in the same receipt directory is explicitly
partial, not a training dataset. Disabling default viewport updates
then produced seven full reaches (46 transitions) before the clock
stopped at the start of episode eight. The failed run and partial data
are preserved as `seven-episodes.log` and `seven-episodes-partial.json`;
they do not establish end-of-run hold or shutdown. The next independent
acceptance run is bounded to four complete episodes, enough for the
fixture's episode-disjoint train/validation/test split, with the
watchdog still required after the last command.

The independent CPU MuJoCo check exercised signed joint position targets
at the same declared 0.2 s control period. Two 8-step SDK behavior-cloning
fits reloaded the first updated tensors and used an episode-disjoint split.
This is only a native MuJoCo/data-fit check, not the three-lane proof.
ROS adapter and local-fit regressions: 72 passed, two skipped.
Scratch invocations and receipts: `/tmp/opencode/nexuml-isaac-sil-PvOcGn/`.
Replay that comparison with `bash /tmp/opencode/nexuml-isaac-sil-PvOcGn/compare.sh control bridge clock`.

**Same-host peer NCCL and co-located native DDP:** requires two compatible
GPUs in one worker, not the two-node topology already tested. On an
allocated worker with two visible GPUs, run the actual collective first.
The same preflight can be launched across nodes using an approved torchrun
rendezvous instead of `--standalone`.
The available RTX nodes each advertise one GPU. The inventory's eight-GPU
host reports V100 devices and a 535-series driver, outside the pinned
Isaac/CUDA 13 lane; separate pods on RTX nodes do not qualify same-host P2P.

**DGX hardware check:** `rglitza/nex212-dgx-pair-1k3c4i` received two
Tesla V100-SXM2-32GB devices on one node with host driver 535.247.01.
The headless PyTorch 2.5.1 / CUDA 12.1 image ran verified **1 MiB direct
CUDA peer copies in both directions** and two-rank scalar and 1 MiB
all-reduces with NCCL 2.21.5; the channels reported `P2P/CUMEM`. The
owned job exited successfully and was deleted. No driver, node or pool
changes. Replay and image digest: `/tmp/opencode/nexuml-dgx-pair-1k3C4I/`
(`submit.sh`, `pair.py`, `placement.json`, `run.log`).

This qualifies the tested V100 pair on CUDA 12.1, not the current
Isaac/CUDA 13 runtime. NVIDIA's [CUDA compatibility guide](https://docs.nvidia.com/deploy/cuda-compatibility/minor-version-compatibility.html)
requires driver 580 or newer for CUDA 13 minor-version compatibility;
the V100 is Volta (`sm_70`), below CUDA 13's supported GPU targets.
No Isaac, TorchRL PPO, native RGB or split learner workload ran on this
pair. Tasks 2.2 and 2a.4 remain unchecked.

```bash
.venv/bin/python -m torch.distributed.run --standalone --nproc-per-node=2 \
  tests/fixtures/nccl_preflight.py
.venv/bin/python - <<'PY'
from nexuml.core.config import ResolvedConfig
from nexuml_library.scenarios.reinforcement.isaaclab import isaac_cartpole_ppo

spec = isaac_cartpole_ppo(total_frames=2048, frames_per_batch=1024, num_envs=64)
spec.training.devices = 2
spec.training.strategy = "ddp"
spec.training.collector.env_device = "cuda"
spec.training.collector.storing_device = "cuda"
ResolvedConfig.from_scenario(spec).save("peer-ddp.yaml")
PY
.venv/bin/python -m torch.distributed.run --standalone --nproc-per-node=2 \
  -m nexuml.execution.worker --config peer-ddp.yaml
```

**Same-host split and separate inference (2.2):** requires two compatible
logical GPUs. Compare to the same command without the device overrides,
then run the placements below. Capture actual allocator/transfer and terminal
state evidence; CLI completion alone does not establish peer-to-peer copies.

```bash
NEXUML_RUN_SIMULATOR_TESTS=1 TMPDIR=/tmp/opencode OMP_NUM_THREADS=1 \
  .venv/bin/python -m pytest -q tests/core/test_isaaclab_integration.py \
  -k native_ppo_placement
for inference in cuda:0 cuda:1; do
  nsys profile --trace=cuda,nvtx --output="$EVIDENCE/split-${inference#cuda:}" \
    .venv/bin/nexuml train isaac-cartpole-ppo \
    -O training.devices=1, -O training.collector.env_device=cuda:0 \
    -O training.collector.storing_device=cuda:0 \
    -O "training.collector.policy_device=$inference" \
    -O training.total_frames=2048 -O training.frames_per_batch=1024
  nsys stats --report cuda_gpu_mem_size_sum "$EVIDENCE/split-${inference#cuda:}.nsys-rep"
done
```

**Optional same-host native fit/evaluation overlap (4.4):** on a two-GPU worker,
run a single native fit on `cuda:0` with snapshots in a child on `cuda:1`.
Capture concurrent process/device activity, snapshot frame/digest receipts,
and cleanup on completion and cancellation; command success alone is not
an overlap measurement.

```bash
.venv/bin/python - <<'PY'
from nexuml.core.config import ResolvedConfig
from nexuml.core.types import ProcessEvaluationSpec, RLEvaluationSpec
from nexuml_library.scenarios.reinforcement.isaaclab import isaac_cartpole_ppo

spec = isaac_cartpole_ppo(total_frames=8192)
spec.training.evaluation = RLEvaluationSpec(
    episodes=1, at_start=True, every_n_frames=2048, max_steps_per_episode=16,
    process=ProcessEvaluationSpec(device="cuda:1", scheduling="skip_if_busy"),
)
ResolvedConfig.from_scenario(spec).save("native-overlap.yaml")
PY
.venv/bin/nexuml train --config native-overlap.yaml
```

**Distributed Viser (4a.6):** after the headless peer DDP test, generate
the same `peer-ddp.yaml` with this addition before saving, and rerun its
torchrun command with a prepared private loopback browser route. Verify
only rank 1 listens, disconnect without changing training counters or
policy, then cancel and confirm the listener closes.

```python
from nexuml_library.environments.isaaclab_config import ViserSpec
env = spec.interaction.environment
spec.interaction.environment = env.model_copy(
    update={"viewer": ViserSpec(train_rank=1, port=17391, max_visible_envs=2)}
)
```

**Multi-node independent collection (3.4/3.5) and CI profile (6.3):**
Use the separately pinned learner and native worker inputs from the
[three-node Kit-less fit and resume](#cluster-follow-up). The replayable
Jobs harness verifies actual actor nodes, CUDA learner batches, versions
and exported frames; logical device indices alone do not prove placement.
That receipt does not qualify grouped remote tasks or stock-worker full Kit.
Use the authenticated dashboard tunnel below if external ingress trust is
unavailable.

```bash
curl --fail --cacert "$RAY_CA_BUNDLE" "$RAY_API_SERVER_ADDRESS/api/version"
.venv/bin/nexuml backend preflight --config "$QUALIFIED_COLLECTOR_CONFIG"
REQUESTS_CA_BUNDLE="$RAY_CA_BUNDLE" .venv/bin/nexuml train \
  --config "$QUALIFIED_COLLECTOR_CONFIG"
```

The config uses `ray-jobs-sdk` with one learner GPU, `collector.backend:
ray`, `num_collectors: 2`, `collector.ray.num_gpus: 1`, actor role
selectors, prepared `py_executable` and CPU object-store storage. Also
reserve the evaluator GPU if testing periodic native snapshots. Do not
rerun with TLS disabled or on the idle-inventory assumption.
For full Kit on stock workers, the
[wheel audit](ray-rollout-placement.md#worker-dependency-setup-diagnostic-34-not-native-qualification)
records `idna-ssl==1.1.0`, `antlr4-python3-runtime==4.9.3` and
the exact Isaac Lab source pin. The last two have reviewed image wheels;
full Kit still needs an approved stock-worker binary closure.

**WebRTC runtime and media (4a.4):** run the ordinary `nexuml play` command in the
[WebRTC how-to](../../../../docs/src/content/docs/how-to/isaac-native-configuration.mdx#native-webrtc-playback)
on an approved private graphics worker, with Vulkan/NVENC, TCP 49100 and
UDP 47998. Require client-decoded policy motion and released sockets on
exit. Prior TigerVNC playback remains qualified; a Kit editor session
or open signaling listener does not count as a policy stream.

```bash
timeout -k 10s 300s .venv/bin/nexuml play "$POLICY" --scenario-file "$PLAY_SCENARIO" \
  --viewer webrtc --device cuda:0 --num-envs 1 --steps 120 --real-time
```

The installed-wheel playback test in the prepared Isaac image reached
Vulkan/RTX initialization but timed out twice (150 s and 100 s), using
both the explicit minimal rendering experience and the maintained Lab
streaming selection. Neither showed a signaling receipt, policy ticks,
or a client connection. Kit logged OmniHub and NGX problems; the logs do
not establish the low-level graphics cause. A separate native-only
`KitLauncher` run through the image's `/usr/local/bin/nexuml-isaac` entrypoint
also timed out (85 s), with no NexuML imports, task, policy or local-toolbar
settings. Its 45 s traceback stopped in Isaac Sim's
`SimulationApp._wait_for_viewport` → `_update_without_ready`. This
reproduces the **prepared-runtime startup failure** outside the training
and playback code. First rerun `kit_only.py` in the approved graphics
profile; require `KIT_ONLY_SIGNAL_LISTENER` before repeating the playback
test. The approved external media client is still a separate gate.
No host ports were published. Script and stack:
`/tmp/opencode/nexuml-kit-only-stream-3dYSbY/`. Playback receipts:
`/tmp/opencode/nexuml-stream-configured-6hHQ5o/` and
`/tmp/opencode/nexuml-stream-native-experience-Zb1wOX/`.

The standalone NetBird pod recipe is documented in
[`.k8s/isaac/README.md`](../../../../.k8s/isaac/README.md#try-standalone-policy-playback).
A fresh protected vendor-control Job (`nex212-vendor-gkkfl1`) did not
start: the scheduler reported insufficient GPUs/memory on the cached
candidate nodes. The Job was deleted without using the existing
workstation pod or changing network policy. The same vendor command
in a local Docker container with no network reached renderer startup
but did not produce the vendor ready marker in the retained log.
Docker attach did not capture the harness's socket checks, so this is
not a signaling or NetBird media receipt.
Manifests, scheduler events, launcher script and logs:
`/tmp/opencode/nexuml-vendor-stream-control-gkKfL1/` and
`/tmp/opencode/nexuml-local-vendor-stream-control-hKK9G2/`.
The repeat captured socket checks inside the isolated container. The
vendor CLI opened TCP 49100 on the RTX 4080 SUPER (driver 610.43.03).
The immediate shutdown check still found that listener after the
wrapper stopped, so the test removed its container without starting
the paired Python process. This qualifies signaling only, not the
vendor ready marker, graceful release, or decoded media.
Receipt: `/tmp/opencode/nexuml-vendor-control-receipt-y4CEgm/`.
In a separate network-isolated container on the same local GPU/image,
the current NexuML wheels also opened TCP 49100 (28 s) before app
initialization returned. At 75 s the watchdog found
`SimulationApp.__init__` still blocked in `_update_without_ready`.
The process exited without policy ticks or the CLI endpoint receipt,
and the socket was closed. A bound port is not evidence that Kit was
ready or that a client could decode media; the remaining failure is
after socket bind, before usable playback.
Receipt: `/tmp/opencode/nexuml-webrtc-signaling-parity-FJNO2S/`.

The same pinned image on an allocated RTX 4000 Ada (`580.126.20`) reproduced
the short-bound result: installed playback bound TCP at 29 s, and the vendor
editor at 31 s. Neither reached a ready receipt in the test window. The
ingress-denied task Job was deleted; it was not a NetBird client test.
Receipt: `/tmp/opencode/nexuml-stream-admitted-NbkGgC/`.

Do not attribute that timeout to the stream extension alone. NVIDIA's
Python example stalled before it enabled the extension, and moving
NexuML's extension enable after Kit launch still hit the startup watchdog.
Extending the baseline's cold bound exposed the actual Python defect:
Kit reached Lab's post-launch setup around 130 s, then failed to import
`omni.kit.widget.toolbar`. Lab initializes that toolbar for livestream as
well as local playback. `24d8a2ec` enables the existing restricted toolbar
in both modes without enabling X11 presentation or authoring in WebRTC.
The patched wheels reached native scene construction with no toolbar
error. In a network-isolated pod/container, supply the required task
assets locally; the initial patched local test lacked the ground-plane USD.
Control logs and exact scripts:
`/tmp/opencode/nexuml-vendor-python-example-fjfMVb/` and
`/tmp/opencode/nexuml-stream-toolbar-HPcKP7/`.

With five checksum-recorded NVIDIA Cartpole assets supplied through
`ISAACSIM_ASSET_ROOT`, the same installed wheels ran **120 steps / 120
transitions**, exit 0, in a network-isolated container on the RTX 4080 SUPER.
The endpoint receipt showed TCP `0.0.0.0:49100` and UDP `awaiting client:47998`.
A second process observed changing native policy observations and sent
SIGTERM after five steps; it exited 143. Neither process left a TCP listener
or UDP socket on the requested ports. This proves server-side playback
and shutdown, not UDP delivery or decoded frames. Reproduce from the
receipt directory with the preserved wheels and assets:

```bash
d=/tmp/opencode/nexuml-stream-toolbar-HPcKP7
sha256sum -c "$d/wheels.sha256"
sha256sum -c "$d/assets.sha256"
RECEIPT="$d/replay-complete" WHEELS="$d/wheels" ASSETS="$d/assets" \
  bash "$d/run-with-assets.sh"
RECEIPT="$d/replay-cancel" WHEELS="$d/wheels" ASSETS="$d/assets" PROBE="$d/cancel.py" \
  bash "$d/run-with-assets.sh"
```

The patched non-preempting cluster replay could not schedule, including
after broadening the allowed RTX models and staging the same asset set.
Both owned Jobs were deleted; no existing workstation, enrollment or
network settings changed. The exact qualification script and scheduler
events are in `cluster.sh`, `cluster-ada-admission.log`, and
`cluster-admission.log` in the receipt directory. Use the
[standalone private pod profile](../../../../.k8s/isaac/README.md#try-standalone-policy-playback)
for the actual NVIDIA client/UDP test, not the isolated harness.
Local Kit regression on private Xvfb passed **24 steps / 48 transitions**
and cleared the native context:
`/tmp/opencode/nexuml-toolbar-local-regression-xBDJbZ/`.

Follow-up private-viewer readiness at `37e555ee`: no authorized NVIDIA
client or route to a task-owned playback workload was available. The
compatible Ready node set advertised 15 GPUs with 15 already requested;
this was an API snapshot, not a new admission attempt. The previously
forwarded X11 display `:11` could not be opened. The local server receipts
and wheel/asset checksums still pass; neither a running NetBird sidecar nor
an X11 proxy socket qualifies the client path. No existing workstation
was used. Checks and receipts:
`/tmp/opencode/nexuml-4a4-private-readiness-jKTxfc/`.

After the workstation was recreated, Kit reported the full streaming
app loaded and TCP signaling listening. The operator then supplied a
screenshot of the decoded Isaac editor and its rendered viewport in the
NVIDIA WebRTC Streaming Client over NetBird. This confirms the recovered
editor video path, not live policy motion or playback socket cleanup.
Server receipt: `/tmp/opencode/nexuml-workstation-recovery-WX8ETo/`.

The private client test inputs are staged at
`/tmp/opencode/nexuml-4a4-private-capsule-MUSHMk/`. Both wheels match the
passing isolated-server receipt byte for byte. All 15 checksums pass;
an isolated CPU check confirmed the export and scenario are compatible.
The scenario reads `ISAACSIM_HOST` from the prepared pod's `wt0` address.
Follow the bundle's README for the offline install and bounded
18,000-step playback command. The separate private Cartpole Job
`rglitza/nex212-cartpole-nhk9pp` passed admission dry-run with NetBird
injection and an isolated volume. It then waited 15 minutes without
preemption; the scheduler reported insufficient GPUs on 15 nodes.
The Job and its pending pod were removed. Playback never started,
and the recovered editor remained ready. Reproduction script, inputs
check and scheduler events: `/tmp/opencode/nexuml-private-cartpole-nhk9Pp/`.
The retry `rglitza/nex212-cartpole-lmroq3` was admitted on `cip-gpu-2`.
It initialized the native Cartpole and reported the private NetBird
endpoint on TCP 49100, with UDP 47998 awaiting a client. It was still
inside a policy-driven native step when the 20-minute process deadline
sent SIGTERM; it did not report completing the 36,000-step budget.
The native context cleared, both sockets were released, and the Job
was deleted. No decoded policy video was confirmed. Logs and replay
scripts: `/tmp/opencode/nexuml-private-cartpole-retry-lMroq3/`.

The client retry `rglitza/nex212-cartpole-ruwlwk` used the same verified
wheels, policy and assets on `student-worker-5` (RTX 4090, driver
580.126.20). The operator supplied a screenshot of the Cartpole viewport
in the NVIDIA WebRTC Streaming Client and confirmed the cart and pole
were moving. The server recorded an established TCP 49100 connection on
the advertised NetBird address and the policy process owning UDP 47998.
This is decoded policy playback over the prepared private route, not
editor video or a TCP-forwarding test. The editor was not interrupted.
Earlier runs verified normal completion and graceful cancellation without
a client. In the client retry, SIGTERM surfaced in a Kit async callback
at the 30-minute process deadline, but the process did not exit within
the 10-second grace window. The deadline wrapper sent SIGKILL (exit 137).
Both sockets were released and the test Job was deleted; this does not
qualify graceful shutdown after a client session. The editor remained
ready. Optional forwarded Windows X11 was unavailable. Exact launch
scripts, logs and socket receipt:
`/tmp/opencode/nexuml-cartpole-client-retry-RuWlWk/`.

**Real ROS 2 three-domain and mixed-objective proofs (1b/6.2a):** no
authorized episodes with a matching embodiment, calibrated controlled
joints, units, timing and held-out splits were supplied. The
[local-fit handoff](local-fit-handoff.md) names those prerequisites.
Do not run a synthetic/real mix or physical control as a substitute.

## Cluster follow-up

Kubernetes API access and a loopback-only port-forward to the existing Ray
dashboard allowed normal Jobs submissions without changing ingress trust or
bypassing TLS on the external endpoint. Do not use this tunnel for WebRTC.

- `nex212-gpu-roles-c11c8d68`: a `STRICT_SPREAD` reservation delivered
  three distinct Ray nodes and three whole GPUs (RTX 5080, 4070 and 4000 Ada).
  Each worker confirmed its assigned accelerator and device UUID. This
  proves scheduler admission, not training. The probe released its owned
  placement group. Receipts: `/tmp/opencode/nexuml-ray-gpu-admission-ZX4sW5/`.
- `nex212-nccl-fabric-da7c3c56`: actual **two-node NCCL**, RTX 4070 and
  RTX 5080, Torch 2.11.0+cu130, NCCL 2.28.9, network socket transport.
  Scalar and 1 MiB all-reduces matched the exact sums on both GPUs.
  The stock worker images were unchanged; Torch was installed from wheels
  into job runtime environments. This does not prove native simulation or
  replica updates. Receipts: `/tmp/opencode/nexuml-ray-nccl-plain-5sk1VB/`.
- `nex212-peer-e1608057`: **two-node native PhysX PPO via torchrun**, using
  the pinned workstation image and installed NexuML wheels on two RTX
  4000 Ada pods. Peer collectives ran before Isaac startup. Eight native
  environments per rank retained rollout/action tensors on CUDA; actor
  and critic parameters matched bit-for-bit across ranks after each
  global batch. Training reached 256 frames/eight optimizer steps and
  exported only on rank zero. A fresh public-worker invocation resumed
  to 384 frames, with seeds 49 and 57 rather than 17 and 25. Both contexts
  cleared and both jobs completed. Rank one's torchrun agent warned about
  the TCPStore exit barrier after the resume; this did not prevent either
  completion receipt. This is not same-host CUDA P2P or Ray Train evidence.
  Setup, proof scripts, wheel hashes, placement and cleanup receipts:
  `/tmp/opencode/nexuml-pod-physx-peer-cached-r8xd2J/`. From the repository
  root rerun `bash "$EVIDENCE/run-pods.sh" "$EVIDENCE"` using that receipt
  directory and substituting a currently approved cached RTX worker in
  `job_manifest.py` if needed.
- A separate two-pod PhysX run injected a native step error on rank 1
  before the first PPO update. Rank 0 reported a collective rollout
  failure naming rank 1; both simulators cleared and both torchrun
  processes exited nonzero before the deadline. The two owned Jobs and
  their config map were removed.
  Receipts: `/tmp/opencode/nexuml-pod-ddp-failure-u1KcXp/`.
- Initial prepared-image jobs were scheduled to GPU nodes but took longer
  than the wait window to pull the image from Harbor. An extended
  attempt verified the pinned image and CUDA runtime on one RTX 4000
  Ada; the other pod could not allocate the GPU on the node targeted
  for its cached image. No changes were made to the old workstation,
  worker pools, nodes, or networking. Receipts:
  `/tmp/opencode/nexuml-pod-peer-kfKet2/` and
  `/tmp/opencode/nexuml-pod-peer-long-Pz4zu8/`.
- On a subsequently allocated RTX 4000 Ada, the installed CLI fit and
  exported 64 PhysX frames (four optimizer steps). The protected WebRTC
  play process stalled before the listener, first at Kit UI setup and
  again in `SimulationApp._update_without_ready` after removing local
  X11/toolbar options and the authoring experience. No external media
  test was possible. Receipts: `/tmp/opencode/nexuml-pod-stream-cached-H7C5hk/`
  and `/tmp/opencode/nexuml-minimal-stream-pod-LdDUuJ/`.
  Separate one-variable checks of renderer idle settings and an Xvfb
  display did not get past native startup either. No unqualified
  rendering overrides were retained. Local Kit still ran 12 native
  transitions and cleared its context after the streaming-only change.
- The Kit-less Newton/Ray profile resolves with binary wheels while
  omitting the full Isaac Sim extra and its `idna-ssl` dependency. The
  reviewed Lab and ANTLR wheel hashes matched; the Lab install retained
  genuine VCS metadata via the existing offline cache workflow. See
  `/tmp/opencode/nexuml-kitless-binary-nik4LR/` for the hash-qualified
  dependency list and actual 239-package install with clean `uv pip check`.
  Ray Train's placement-group cleaner inherited the GPU-only interpreter
  and could not launch on the unmounted stock head; the first fit was
  intentionally stopped. This does not establish a binary PhysX profile.
- `nex212-kitless-ddp-37b358db`: **two CUDA Ray Train ranks** ran
  Kit-less Newton/MJWarp Cartpole, 256 global frames/eight optimizer
  steps, and resumed from the Ray-staged checkpoint to 384 frames/12
  steps with fresh simulators. The job-local command launched the
  verified Python prefix on training workers and the stock Ray Python
  on the head where Ray Train's placement cleaner runs. No base
  interpreter installs or runtime image changes. Reproduction and
  install, fit and resume receipts:
  `/tmp/opencode/nexuml-kitless-head-safe-IUn2Cj/`.
- `nex212-native-eval-491fd21a`: **native GPU learner and GPU snapshot
  evaluator on distinct Ray nodes**. The learner fit Kit-less Cartpole
  to 4,096 frames. The evaluator task was in `RUNNING` state before and
  after each of the 16 PPO batches. Two fresh-process snapshot receipts
  retained frame 0 and 4,096 and different hashes; the final evaluation
  drained even though the periodic snapshot was skipped while busy.
  The initial `working_dir` run timed out without a receipt; the passing
  run shipped input files with Ray `py_modules` and used a bounded
  16-step evaluation. This was one native learner, not an overlap test
  with multiple DDP ranks. Submission, hashes and logs:
  `/tmp/opencode/nexuml-ray-native-eval-modules-wCUBFF/`.
- `nex212-newton-split-2ebe664f`: two whole-GPU Newton/MJWarp collectors
  and the CUDA learner used three distinct Ray nodes. The fit reached
  128 frames/eight optimizer steps; independent actor identities resumed
  to 192 frames/12 steps. Batches crossed the object store on CPU and
  reached PPO on CUDA with complete versions `[1, 2, 1]`; the Ray state
  API confirmed all four fit/resume actors stopped. This used one Python
  prefix for both roles. A post-fit assertion that no simulator module
  had been imported failed: TorchRL's optional `mujoco.mjx` discovery
  imports the installed `mujoco` parent package even without building a
  simulator. The fit/resume assertions passed, but the isolation
  assertion failed and the wrapper later reported deadline exit 124.
  The logs do not distinguish Python shutdown from prefix cleanup.
  Separate learner dependency isolation remains a distinct gate.
  Receipt: `/tmp/opencode/nexuml-ray-newton-publication-tKLqO8/`.
  Earlier attempts failed the inherited working directory or TorchRL's
  default Gloo rendezvous actor import, not GPU capacity. The current
  adapter publishes weights through the object store without that actor.
- `nex212-newton-split-0f237f78` passed the same three-node fit and resume
  with **separate hash-pinned binary environments**: 240 native worker
  packages and 126 learner packages, both with clean `uv pip check`.
  The CUDA learner had no Isaac Lab, Isaac Sim, Newton or MuJoCo
  packages. CPU-staged rollouts arrived on the learner CUDA device with
  complete versions `[1, 2, 1]`. Both exports reloaded at the expected
  frame counts (128 and 192); optimizer steps progressed from 8 to 12.
  Resume created fresh actors using the configured worker seed mapping;
  it did not restore simulator trajectories. The job succeeded and Ray
  state confirmed all four owned collector actors stopped.
  Reproduction, binary locks, wheel hashes and cleanup:
  `/tmp/opencode/nexuml-ray-newton-lean-iEIzKG/`.

- `nex212-peer-d12f1247`: two native CUDA ranks ran Newton/MJWarp with
  Viser on rank 1 only. Chromium connected through an authenticated
  loopback Kubernetes tunnel; rank 1 saw the client then its disconnect,
  and the browser exposed no simulator mutation controls. The visible
  subset was bounded to two environments. Both ranks finished 256 frames
  and eight optimizer steps with matching weights; the listener closed
  before the job exited. The browser handshake deliberately pauses the
  acceptance harness, so this does not measure spectator overhead.
  Logs, screenshot and replayable harness:
  `/tmp/opencode/nexuml-pod-ddp-viser-handshake-tlzKGz/`.
  A second run injected coordinated Lightning cancellation while a
  browser was attached; both ranks unwound and the selected listener
  refused further connections before exit.
  Receipt: `/tmp/opencode/nexuml-pod-viser-cancel-EXRtDM/`.
- Matched two-node Newton Cartpole timing with and without a connected
  spectator on rank 1: 16 environments per rank, 512 global frames per
  rollout, 4,096 frames and 64 optimizer steps per fit. On the same GPU
  pair, median warm batch time was **63.8 ms headless vs 86.8 ms with
  Viser** (about 36% longer, or 8.0k vs 5.9k frames/s). This is one
  matched pair, excluding startup and browser handshake, not a universal
  overhead estimate. Receipt: `/tmp/opencode/nexuml-pod-viser-timing-MFRJs7/`.

Copy the Ray Jobs submission and its input directory to a new `$EVIDENCE`
directory to preserve prior receipts. Run from the repository root.
This dashboard-only tunnel is not a media route:

```bash
(
  kubectl -n ray-cluster port-forward --address 127.0.0.1 \
    svc/ray-cluster-kuberay-head-svc :8265 > "$EVIDENCE/tunnel.log" 2>&1 &
  tunnel=$!
  trap 'kill "$tunnel" 2>/dev/null || true; wait "$tunnel" 2>/dev/null || true' EXIT
  env -u RAY_ADDRESS -u RAY_API_SERVER_ADDRESS TMPDIR=/tmp/opencode \
    .venv/bin/python "$EVIDENCE/submit.py"
)
```

To rerun the two-node NCCL probe, use one terminal for the authenticated
Kubernetes tunnel and another for the submission:

```bash
kubectl -n ray-cluster port-forward --address 127.0.0.1 \
  svc/ray-cluster-kuberay-head-svc 18265:8265
```

```bash
input=$(mktemp -d /tmp/opencode/nexuml-peer-input-XXXXXX)
cp tests/fixtures/{nccl_preflight,ray_nccl_probe}.py "$input/"
env -u RAY_ADDRESS -u RAY_API_SERVER_ADDRESS .venv/bin/ray job submit \
  --address http://127.0.0.1:18265 --working-dir "$input" --entrypoint-num-cpus 0.1 \
  --runtime-env-json '{"env_vars":{"UV_CACHE_DIR":"/mnt/data/uv-cache"}}' \
  -- timeout -k 15s 890s python -u ray_nccl_probe.py --pool-resource pool_gpu_workers
```

### Full Cartpole fit and held-out evaluation

`rglitza/nex212-cartpole-viser-f95pgf` trained the documented Newton/MJWarp
Cartpole recipe on one RTX 4090: **2,097,152 frames, 10,240 optimizer
steps**, then exported and saved its checkpoint. The private Viser
browser connected, loaded the training scene and live-plot controls, and
the server stopped normally after the roughly 65-second fit. TensorBoard
recorded 256 rollout updates. The existing editor was not interrupted.

The first evaluation's TensorBoard writer failed during finalization.
The evaluation-only retry `rglitza/nex212-cartpole-heldout-7rkzgy` read
the same export with loggers disabled, ran the 32 reset seeds starting
at 10000, and exited successfully. All 32 episodes reached the native
300-step horizon with no early termination or evaluator cutoffs. Mean
return was **4.895** (SD **0.073**); the near-ideal reference is 5.
The environment did not emit a success flag. This is one training seed,
not a multi-seed study or a comparison against a matched untrained run.
Reproduction scripts, viewer and TensorBoard receipts, and evaluation
log: `/tmp/opencode/nexuml-cartpole-viser-full-f95Pgf/` and
`/tmp/opencode/nexuml-cartpole-heldout-7rKzGy/`.

### Official Isaac packages on a fresh GPU pod (§6.3)

The workspace now pins NVIDIA's published `isaaclab==3.0.0` in its one
generated `uv.lock`. No other dependency versions changed. The
published wheel's 2,379 Python, Kit and TOML files matched the previous
qualified build byte for byte. Package-index installs do not carry Git
metadata: NexuML now checks their installed version and import path,
while still checking revisions on VCS installs and source checkouts.
This replaces the scratch wheel delivery and manifest checks below.

`rglitza/nex212-isaac-official-wbqxn` installed 297 packages with
`uv sync --locked --python 3.12 --extra isaac` on an RTX 4090
using `python:3.12-bookworm` and a checkout on `seaweedfs`. CUDA 13.0
was available; the original NexuML Git-metadata gate stopped the first
native run before launch. The fix is covered by index-install tests for
Newton and PhysX. `uv pip check` reported the existing workspace
overrides against upstream `isaacsim-kernel` (`urllib3`, `requests`)
and `ovphysx` (`packaging`) pins. No new overrides or custom wheel
inputs were added. Normal `uv sync` built `idna-ssl` and ANTLR from
their upstream PyPI source distributions.

The retry, `rglitza/nex212-isaac-official-e7evdb`, installed
297 packages into an empty, pod-local environment with `--no-editable`.
On an RTX 5080 (driver 580.126.20), the installed SDK fit and resumed
Newton Cartpole from **32 to 48 CUDA frames** and **8 to 12 optimizer
steps** with fresh native contexts, both exports reloaded, and no Kit
on either fit. Using the same interpreter, a short PhysX fit started Kit
and produced a policy that the installed `nexuml play --viewer headless`
ran for **24 steps / 24 transitions**. The test finished successfully,
the job was removed, and the editor remained ready.

Replay inputs and complete logs:
`/tmp/opencode/nexuml-official-isaac-pod-E7EVdb/` (`job.json`,
`pod-run.sh`, `smoke.py`, `run.log`). The SeaweedFS checkout and lane
receipts are under `nexuml/isaac-workstation/runs/nex212-isaac-official-e7evdb/`;
the pod-local environment and cache were not retained. The retry still
reported the same three `uv pip check` metadata conflicts; the maintainer
accepted these exact pins for the verified workspace profile. No override
was added. This closes §6.3 for the supported runtime profiles:
the lock-backed learner and headless native paths, the existing prepared
graphics image, and the previously qualified DDP, Ray collection and
evaluation lanes. The fresh-install lane did not test windowed/WebRTC
graphics or OvPhysX. Same-host split remains open under 2.2 and 2a.4.

## Post-merge checks

- Verified local browser Viser train/replay, read-only parity, failure and
  cancellation cleanup, plus isolated sensor/trajectory storage. **3
  passed** with existing Chromium; no distributed native rank claim.
  Receipts: `/tmp/opencode/nexuml-viser-local-browser-v2/`.
- The installed learner used the binary lock with the `reinforcement`,
  `ray` and `library` extras and both application wheels. `uv pip check`
  passed, and the installed CLI again trained 32 frames on `cuda:0` and
  replayed eight CPU ticks. The disposable environment was removed after
  preserving wheels, package versions, hashes and receipts.
- The existing opt-in Isaac CI job now exercises the same generated
  `uv.lock`: a fresh learner prefix uses `--no-default-groups
  --no-install-workspace --no-build` with the three existing extras, then
  installs the two application wheels. With the regenerated lock, CUDA
  passed the 126-package check (Torch 2.11.0+cu130, TorchRL 0.14.0,
  TensorDict 0.14.2), confirmed no simulator packages, and fit/exported
  32 frames. Resume entered training with 32 frames and eight restored
  optimizer steps, then reached 48 frames and 12 steps. Both exports
  reloaded. This CI smoke validates direct PPO. Exact step and log:
  `/tmp/opencode/nexuml-locked-cuda-resume-OkQAgL/{run.sh,ci.log}`.
- A temporary Kit-less dependency-group trial consumed the same workspace
  resolution after staging the already approved Lab and ANTLR artifacts.
  Its 240-package prefix passed `uv pip check`, ran 32 native CUDA
  Cartpole frames/eight optimizer steps and reloaded the export without
  Isaac Sim. The trial required `--inexact` and skipping both packages
  during sync; it is not the requested clean install and that group was
  not retained. `uv sync --locked --extra isaac --no-build` into an
  empty prefix fails first on the Lab Git source. Binary-only resolution
  also rejects Isaac Sim 6.2's `idna-ssl==1.1.0`, which has no usable
  wheel. A compatible upstream release or an approved binary source is
  needed; no alternate lock, source build or dependency omission added.
  Official PyPI/NVIDIA index and upstream release metadata exposed no
  matching Lab or ANTLR wheel source. The two approved local wheels
  could install as direct references, but uv recorded an archive
  origin, not a VCS commit (even with the approved SHA256 in the URL).
  A future wheel source must also preserve verifiable revision identity
  for the runtime and Viser checks; a version-only install is not enough.
  Receipts: `/tmp/opencode/nexuml-package-lane.quhTJJaf/` and
  `/tmp/opencode/nexuml-staged-kitless-lock-Jkfajr/`. Archive origin:
  `/tmp/opencode/nexuml-direct-wheel-provenance-ZxfpqH/`.
- The follow-up found no retained upstream Lab wheel artifact for the
  exact commit. Fresh `uv sync --locked --no-build` still rejected the
  Git requirement with the genuine reviewed cache available; the
  workaround in the prepared image uses `uv pip install` and does not
  establish a clean workspace sync. The ANTLR wheel on piwheels does
  not match the reviewed hash. Its unapproved `idna-ssl` wheel imports
  `ssl.match_hostname`, which Python 3.12 no longer provides. The
  checked NVIDIA index did not offer a newer 6.2 kernel wheel. The
  remaining inputs are a supported immutable Lab binary with verifiable
  revision identity, approved ANTLR wheel delivery, and a compatible
  full-Kit dependency fix. Neither project manifest nor the lock was
  changed. Probes: `/tmp/opencode/nexuml-package-6.3-followup.TTaxhz8Z/`.
- NVIDIA's 6.2 packaging source and published CPython 3.12 Linux wheel
  metadata both list `idna-ssl` unconditionally under `isaacsim-kernel`.
  A scan of the wheel's Python and configuration files found the pin,
  but no `idna_ssl` import or patch call; that does not prove external
  extensions or native binaries never need it. No checked official 6.2
  profile keeps Kit PhysX, RTX and interactive playback while avoiding
  the kernel dependency. No packages were omitted.
  Source and metadata receipts: `/tmp/opencode/nexuml-idna-upstream.Qtil4Yjc/`.
- A disposable copy of the whole workspace replaced only the Lab and
  ANTLR artifact sources with the two reviewed local wheels and added a
  Kit-less group (Lab without the `isaacsim` extra, CUDA Torch/torchvision).
  `uv lock` generated one lock for that copy: 388 packages and no version
  changes versus the checked-in lock. A fresh `uv sync --locked --no-build`
  installed 238 dependencies without source builds or native package skips.
  Both installed application wheels brought the count to 240;
  `uv pip check` passed and Isaac Sim was absent. The unmodified runtime
  rejected the wheel's ordinary archive origin. The first runtime fix
  verified the local wheel's SHA-256, its install records and the
  imported Lab entry point without generating fake VCS metadata.
  The installed Kit-less Newton Cartpole fit and fresh-context resume
  passed on CUDA: **32→48 frames, 8→12 optimizer steps**, both exports
  reloaded, and both simulators closed.
  Exact replay (requires the preserved generated lock, artifacts, and
  cached dependency wheels):

  ```bash
  bash /tmp/opencode/nexuml-kitless-wheel-lock-rEiKHN/replay.sh
  ```

  The generated test lock is not tracked or a second runtime lock.
  Removing the local wheel inputs made `uv lock --check --offline` and
  even the simulator-free learner's `uv sync --locked --dry-run` fail on
  metadata. As a result, the shared lock was not switched to local
  paths. Stable delivery of these wheel inputs is still required for a
  portable native worker install; full Kit additionally retains the
  upstream `idna-ssl` edge. Viser, Arena and full Kit were not qualified
  with the archive-origin path.
- An isolated loopback HTTP test served the same two wheels by URL.
  `uv lock` recorded their exact SHA-256 values and a fresh native
  `uv sync --locked --no-build` passed `uv pip check`. After shutting
  down the wheel endpoint, a fresh uv cache still passed the offline
  lock check and the simulator-free learner's locked install plan.
  This avoids the local-path check failure. Plain URL sources and
  PEP 508 URL requirements with SHA-256 fragments both produced PEP
  610 archive metadata without a digest after locked sync. This test
  was not a published endpoint or a stock-worker deployment. The checked
  upstream Lab release lists demo assets, not the exact wheel; the
  existing repository publishes the two NexuML packages, not
  third-party wheels. Probe and receipts:
  `/tmp/opencode/nexuml-kitless-url-QJ3fWb/probe.py` and
  `/tmp/opencode/nexuml-kitless-url-sync-Gg5Ovu/` and
  `/tmp/opencode/nexuml-kitless-pep508-WlOCl0/`.
- The native runtime now matches the installed RECORD manifest to the
  reviewed Lab wheel and verifies all 3,194 hashed payload files before
  accepting archive-installed Lab, without reopening the source archive
  or relying on a version string. A new empty environment repeated the
  URL-based locked sync and installed both NexuML wheels. After shutting
  down the wheel endpoint, the isolated CUDA process fit and resumed
  **32→48 frames, 8→12 optimizer steps**, reloaded both exports and
  cleared both native contexts. No input wheel was staged in that
  checkout. The simulator-free learner plan and lock check again passed
  with an empty cache and the endpoint offline. Focused tests: **265
  passed**, including a modified installed file and a shadowed import
  rejection. Receipts:
  `/tmp/opencode/nexuml-kitless-url-fit-V4xcpM/`. Re-run from the repo:

  ```bash
  out=$(mktemp -d /tmp/opencode/nexuml-kitless-url-fit-XXXXXX)
  .venv/bin/python /tmp/opencode/nexuml-kitless-url-QJ3fWb/probe.py "$out" --fit
  ```

  This closes the archive provenance and dependency-isolation gaps in
  the Kit-less proof. Shared-lock integration still needs a stable
  wheel URL reachable from CI and stock workers; the loopback URL and
  generated test lock were not committed. Full Kit is unchanged.
- The prepared-image CI smoke now uses the image entrypoint and
  `/env/bin/python`, with checkout sources first on `PYTHONPATH` and
  pulls disabled. The previous checkout `.venv` command failed in a
  clean checkout. The corrected command collected 69 tests offline.
  A local replay of that command filtered to `native_ppo_placement
  and physx-colocated` used the checkout, cached image and five verified
  assets in a network-isolated GPU container. Exit 0, 128 exported
  frames, eight optimizer steps asserted by the fixture, terminal/GAE
  parity, and native context cleanup. This was not hosted CI or a clean
  native workspace install. Workflow command and results:
  `/tmp/opencode/nexuml-package-6.3-followup.TTaxhz8Z/` and
  `/tmp/opencode/nexuml-ci-native-candidate-23Ac3a/`.
- CUDA learner plus native CUDA rollout actor resumed on one shared GPU
  from a partial checkpoint: fresh actor identity, exact restored policy
  and Adam state, policy version 1 in the fresh collector, CPU transport,
  native CUDA learner and 32 frames/eight optimizer steps. **1 passed**;
  `/tmp/opencode/nexuml-final-cuda-transport-v2/`.
- Standalone CUDA and Ray whole-GPU snapshot evaluators both passed again
  after the worker-visible device check (**2 passed**), without a
  concurrent native learner. Receipt: `/tmp/opencode/nexuml-snapshot-assignment-proof/`.
- Role-owner, Ray Train and missing-resource admission suite: **6 passed**.
  The missing actor role timed out without shutting down borrowed Ray.
  Geometry, viewer/provider, CI and DDP guard suite: **152 passed, 17 skipped**.
- Docs check with Node 22.23.4 built both targets and verified rendered
  links; locked dependencies, Ruff and strict OpenSpec passed.
- At `70204139`, both wheels and source distributions rebuilt offline
  and passed the package layout/metadata check (1 passed, 2 opt-in
  resolver checks skipped). Artifacts and hashes:
  `/tmp/opencode/nexuml-stable-artifacts-MLAL8r/`.
- The standard suite at `70204139` passed: **3,776 passed, 154 skipped,
  604 subtests passed**. The final ordered actor graph checkpoint guard
  rejected changed actor definitions before collection and passed the
  focused PPO, grouped, evaluation and DDP suite (**172 passed, 15 skipped**).
- The standard CPU suite at `5835df61` passed: **3,779 passed, 158 skipped,
  604 subtests passed**. The separate real Ray admission/publication slice,
  including partial admission with native-scope-style cleanup, passed
  **3 tests** at `df8f86cb`. CPU suite log:
  `/tmp/opencode/nexuml-decouple-final-cpu-WVutA9/suite.log`.
- Focused type checks pass. The repository-wide type checker still reports
  115 diagnostics with the prepared runtime (including absent optional
  packages and existing fixture issues); the preceding tree reports 126.
- Follow-up regression: real CPU/Gloo **5 passed** (including parity,
  checkpoint resume, failure/cancel and rank-zero export); viewer, native
  definitions/runtime and Ray collector batch **295 passed, 19 skipped**
  before the toolbar fix. The final viewer/runtime slice with the toolbar
  and interface/graphics/port tests **196 passed**. Gloo and batch receipts:
  `/tmp/opencode/nexuml-final-gloo-VUyUlz/` and
  `/tmp/opencode/nexuml-decouple-followup-YX4v5Q/`.
- Parallel follow-up across the non-ROS gates: **142 passed** for visual
  placement guards, native preflight and definitions, and WebRTC.
  Ruff, formatting and targeted typing passed for the placement changes.
  Receipt: `/tmp/opencode/nexuml-nonros-placement-buEULU/`.

```bash
UV_PROJECT_ENVIRONMENT="$(mktemp -d /tmp/opencode/nexuml-native-cold-XXXXXX)/.venv" \
  uv sync --locked --python 3.12 --extra isaac --no-build

TMPDIR=/tmp/opencode CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  NEXUML_RUN_SYSTEM_TESTS=0 NEXUML_RUN_SIMULATOR_TESTS=0 NEXUML_RUN_HARDWARE_TESTS=0 \
  .venv/bin/python -m pytest --basetemp=/tmp/opencode/nexuml-decouple-cpu -q

NEXUML_RUN_SYSTEM_TESTS=1 NEXUML_TEST_RAY_TRAIN=1 \
  TMPDIR=/tmp/opencode OMP_NUM_THREADS=1 .venv/bin/python -m pytest -q \
  tests/execution/test_rl_ddp.py tests/core/test_ray_collectors.py \
  -k 'ddp or ray_train_round_trip or admission'
```

### SO-101 pick-and-place quickstart, clean clone (2026-12-01)

Cloned NexuLibrary `6bcab233` from its local branch, exported the locked
requirements and submitted `configs/robotics/so101_pick_place/ray.yaml`
without source or scenario overrides. Ray job `so101-clean-oflYD3`
**succeeded**: two ranks on distinct GPU workers, 262,144 physical frames,
64 batches and 4,096 optimizer steps. The checkpoint landed under
`/mnt/data/nexuml-runs/so101-pick-place-20261201T163131Z-8df97699`.

Rank zero printed `Viser host: ray-cluster-kuberay-gpu-workers-worker-2md2d`.
A Kubernetes loopback port-forward reached the browser canvas; two live
WebSocket frames showed `/model/shapes/shape_19` change position from
`(6.457, -6.203, 0.130)` to `(6.424, -6.269, 0.148)`. The viewer closed
after capture. Logs, motion receipt and screenshot: `/tmp/opencode/so101-clean-oflYD3/`.

The worker's checkpoint and local replay copy had identical SHA-256
`841f3c937e0e37d7e57cec5c33a5a0d1d092a053c002e9960a35b6a7e2088a46`.
All six actor tensors changed from the shipped imitation weights. Both Adam
optimizers took 2,048 steps; all model and optimizer tensors were finite.

On local GPU replay with the clean clone's task definition, the checkpoint
placed the red cube on blue in **38/64** episodes (59.4%, seeds 9000–9063),
with 26 native truncations and no evaluator horizon limits. The shipped
initial actor previously scored 10/64 on those same seeds. On a disjoint
set (9100–9131), 20/32 had native success; **19/32** also passed the
pre-reset lift, carry, jaw-release and final-pose checks. Seed 9110 missed
the 2 cm horizontal tolerance in the last sampled pre-step pose. Per-seed
poses and scalar evaluation are in `ray-checkpoint-physical.log` and
`ray-checkpoint-evaluation.log` in the receipt directory above.

### SO-101 joint-reach relocation (2026-12-01)

NexuLibrary `68bb487` owns the fixed-gripper task, Arena and demonstration
recipes. The documented direct PhysX recipe completed **50,176 frames** and
**3,920 optimizer steps**. Separately, a fresh process restored a 128-frame
checkpoint: the 12-step replay reached its evaluation horizon (0/1 successes).
RTX capture produced six changing frames (320×240 source, 256×192 GIF).
These check training, restoration and recording, not learned reaching accuracy.

Against installed wheels, 148 private robotics tests passed, including the
Arena recipe tests; the opt-in GPU test also passed backend selection, signed
controls, fixed gripper, held success and timeout checks. The archived learning
receipts revalidated against their original source. Public checks passed for
1,042 affected tests, the opt-in two-base native local fit, isolated installed-wheel
local fit and rendered documentation links. Native Arena was not rerun after
the move: the retained Arena checkout has no working interpreter or attached
container. [Earlier native Arena evidence](arena-native-evidence.md) predates the move.
