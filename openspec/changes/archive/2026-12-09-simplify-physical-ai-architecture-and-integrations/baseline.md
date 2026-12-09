# Pre-change compatibility cases

The reader checks below ran at `29deadec` in the project interpreter before
implementation. Use these artifacts for the comparisons in tasks 4.4, 7.1 and
8.1. The files are retained locally; the checks identify existing behavior,
including reader failures.

## Supervised MNIST

Produced at `29deadec` with the maintained `mnist-resnet` scenario
(`nexuml_library.scenarios.vision.mnist_resnet:mnist_resnet`). Used the existing
local MNIST copy, 40 rows per source, batch size 4, seed 42 and CPU.
`nexuml.training.NexuSession` fit to optimizer step 2 and resumed to step 4
after updating the restored session's step and epoch limits. This proves
restoration and continuation; the loader does not promise exact mid-epoch
sample continuation.

- Artifacts: `/tmp/opencode/nex212-simplify-baseline/mnist/two-steps.ckpt`
  and `model/` in the same directory.
- Exposed inputs: `features` (`float32[1,28,28]`) and `sample_index`;
  target `digit`; output `class_logits` (`float32[10]`);
  `classification_loss`, `accuracy`, `f1`.
- Checkpoint SHA-256:
  `7b517df420bafef12ccff642218b360bff917901f7cee6aa1104cc29032dd155`.
- `nexuml.core.export.load_package` and `load_inference_package` each
  restored 122 state tensors (numeric digest
  `59c893e48c7da11de9d002ed6aacfda03d439e7a3e0f24e2efcf357bd65c5dc6`)
  and reproduced the live model's logits exactly on a unit-valued image.

## SO-101 dataset local fit

Produced at `29deadec` with the public
[`so101_public_bc.py`](../../../configs/lerobot/so101_public_bc.py) recipe and
local ArmnetBench block-stack snapshot at
`5eb6bde28a86e6bd713587bf006b4754c128b027`. For the bounded local fit, use
training episodes 0 and 1, validation episode 40 and test episode 45, with
the recipe's CLI callbacks and exports removed. Use CPU, seed 42, batch
size 32 and a two-step budget.

- `nexuml.training.local_fit_manifest` returned the v1 pipeline-only
  receipt. `local_fit` completed two optimizer steps on 64 of 473 eligible
  training windows. The keys are `observation.state`, `action` and
  `predicted_action` (each `float32[6]`).
- The state contains `stages.Actor.00_LatentRegressionHead.head.0.weight`
  (`float32[6,6]`) and its `bias` (`float32[6]`). Base and result numeric
  digests:
  `fec1e48ae2d54463fae4d95dcf32c6d9da3ed0771ff05243249b177f677a5a4f` →
  `eab48967afa7b03cd783a1af5d201b35be7b2238cbbd92a59122435792f6d36a`.
- `/tmp/opencode/nex212-simplify-baseline/` contains `so101-v1.json`,
  `so101-base.safetensors` and `so101-updated.safetensors`. The updated
  Safetensors file loaded strictly into the freshly compiled pipeline.

## CPU CartPole PPO checkpoint and actor

Produced at `c68071931036f942beffc605d1a802d5817b6527` by
`tests/core/test_reinforcement.py::test_cli_discovery_config_train_and_export_checkpoint[cartpole-ppo]`.
Artifacts are in
`/tmp/opencode/nexuml-pr15-c6807193-pytest-tmp/test_cli_discovery_config_trai1/`:
the `cartpole-ppo` checkpoint under `.experiments` and `cli-policy/`
and `checkpoint-policy/`.

- `load_scenario_from_trainer_checkpoint` restored `cartpole-ppo` and
  `policy_evaluation.episodes=2`. The checkpoint reports 32 frames, two
  rollout batches, global step eight and 38 named state tensors. Numeric
  digest: `65509eed09e58f568237ba07ccede44061256d480a1a9c7bf2391ce337054c44`.
  Checkpoint SHA-256:
  `3f31b79d56f3fae7a9f73485e689b0cad04bce6a0f8aac1ee6194f61d3f283de`.
- `load_package` (checkpoint export), `load_inference_package` (fit export)
  and `create_runtime_artifacts_from_trainer_checkpoint(require_policy=True)`
  returned the same actor numerically. Its six tensors are the weights and
  biases of `pipeline.stages.policy.00_PolicyHead.model.{0,2,4}`; digest
  `1cc2cc5f16c1ef273734107e2f91313c569af50601c885c49be213a2ed3ab62d`.
  Input `observation` is `float32[4]`; output `action` is categorical.
  All three readers decoded action `0` from the zero observation.

## Earlier artifacts that already fail to restore

- The October 1 tutorial FashionMNIST artifact used an editable NexuML 0.2.1
  checkout whose exact source revision could not be established. Its checkpoint
  exposes optimizer step 1,594 and contains 32 tensors, but the current
  checkpoint and package readers report the missing `ResNetEncoder@1`
  component. The current MNIST example above uses `ResNet@1`.
- The [older native CartPole run](../archive/2026-12-03-decouple-simulation-learning-and-evaluation/baseline.md#direct-correctness-and-performance)
  at `c745927b505b1ca2402186217949c7d454e8ee45` saved `IsaacLabEnvironment@2`
  with null `contract` and `bindings`. At `29deadec`, both package readers
  and the checkpoint scenario reader reject those values. The saved actor
  metadata retains the historical `[4]` observation, one continuous action,
  and 256 completed frames. This does not authorize inferring a physical
  binding from tensor shapes or treating inference as exact continuation.

## Clean workspace and distribution checks

Lock SHA-256: `9786f191615454dfe6280b71b6ca7edc51907b6d85d50e3ca583c723119e2250`.
`uv lock --check` passed. A fresh explicit environment synced the
`physical-ai` group with the existing source-build allowlist and an offline
uv cache. A second fresh environment synced using the CI command with
`--dev`. Each imported Isaac Lab 3.0.0, Sim 6.2.0.0, TorchRL 0.14.0 and
LeRobot 0.7.0 in the same interpreter. The lock's registries were PyPI,
NVIDIA PyPI and the PyTorch CUDA index, with Arena and cuRobo from their
upstream GitHub repositories. These are installation checks; simulator
acceptance is separate.

A third clean sync with `--no-default-groups --extra library` discovered
the supervised/industrial base catalog and executed CPU tensors with no
Isaac, LeRobot or TorchRL installed. Both published distributions built
as wheels and source archives; the artifact, optional-dependency and
workflow checks passed (45 passed, two network-backed tests not selected).

## Dependency removal comparisons

The scratch comparisons changed one constraint at a time and ran `uv lock`
against the workspace's official sources. The offline resolver only reused
the untouched lock; its modified cases failed on missing DALI index metadata.
An online control resolved the untouched graph, then the online variants
isolated the restrictions below. Raw solver logs are in
`/tmp/opencode/nex212-resolver-comparisons/`.

| Restriction | Observed result and removal check |
| --- | --- |
| Sim Kernel's NumPy override and the global `usd-exchange` override | Removed. The regenerated lock differs only in the two override entries; installed versions, sources and dependency edges are identical. The workspace's NumPy floor still applies, and the locked Isaac Lab version declares its own USD dependency. |
| Global NumPy marker for Python below 3.14 | Retained. After removing the redundant Kernel entry, removing the global marker also dropped NumPy from the Python 3.12 lock. A replacement must retain a real NumPy runtime selection and pass OpenCV/NumPy encoding plus the native transition tests. |
| Filelock, Transformers | Removing either fails: Sim Core requires Filelock 3.25.2 while LeRobot requires 4.2.1 or later; Lab requires Transformers 5.10.4 while SmolVLA requires 5.22.x. Retry with overlapping upstream requirements and run cross-process Filelock exclusion/release and the native model processor checks. |
| Click, WebSockets | Removing either fails: Kernel's Click 8.3.3 conflicts with the LeRobot Hub client's 8.4.2 floor; Kernel's WebSockets `<15` conflicts with Arena's 16.1.1. Require a clean resolve plus CLI startup, worker communication and the native viewer checks before retiring them. |
| Requests, urllib3 | Removing either fails: Kernel's Requests 2.32.3 conflicts with NexuML's security floor ([CVE-2024-47081](https://advisories.gitlab.com/pkg/pypi/requests/CVE-2024-47081/)); Kernel's urllib3 2.7.0 conflicts with Lab's 2.8.0 minimum. Retry with upstream-compatible security floors and verify HTTP/storage clients and native asset loading. |
| Packaging | Removing the override fails because OvPhysX requires `<24` and supported Ray requires `>=24.2`. Retry when the upstream ranges overlap; check the locked native runtime and Ray worker setup. |
| OpenCV substitution and exclusion | Removing the exclusion resolves two distributions that provide `cv2`. Removing just the substitution leaves the full list of versions unchanged but drops the dependency edge for LeRobot-only installs. Require one provider in both installation selections and verify real PNG and local video decoding before retiring the pair. |
| Ray upper bound and private viewer/collector guards | A lock-preserving Ray solve after removing the upper bound does not test a different release. Keep the compatibility bounds until tasks 5.3, 5.5 and 5.6 pass on their intended replacements, including publication and teardown. |

With the resolved packages, all six headless PhysX and Newton transition
probes passed against native assets; the state/RGB routing probe also passed.
OpenCV encoded and decoded a NumPy RGB frame with one `cv2` distribution.
Filelock passed reentry, cross-process exclusion and release. The LeRobot
checks passed native ACT processor, video-read, fit/resume and package reload;
SmolVLA's config and processor factory imported without downloading weights.
The storage tests passed with the DALI-only test omitted because this profile
does not install DALI. The upstream metadata audit still reports the expected
override differences; its non-zero result is not a native startup failure.
The regenerated lock SHA-256 is
`ae6e53693dac4fe359311474025a7a28111bc3d4335cc86ba31d5b743d6aa7f1`.

## Installed Isaac provenance

The base profile, with no `isaaclab` module installed, resolved `isaac-cartpole-ppo`
and restored its version 2 YAML with the earlier revision field. Fresh manager and
direct CartPole workers for Newton, Kit PhysX and OvPhysX reported their resolved
task/config type, device, Python, selected dependencies, installed `RECORD` digests
and workspace lock digest. All six worker receipts matched the locked test
interpreter; the source-checkout test separately verified the reported Git revision.

The 448 portable/native-admission and Ray Job resume tests passed, including
backend changes rejected before launch, changed sensor geometry rejected before
interaction, and incompatible checkpoint task/backend changes rejected before
learner or simulator allocation. The historical null-contract package still
requires its original reader. Vial application assets and reset data remain
under the NexuLibrary qualification.

## Shared PPO actor and ordered targets

The state-plus-RGB policy with a privileged critic matched the previous
parameter path on outputs, sampled-action log probability and actor gradients.
A fresh process loaded the export and decoded the same actions. The §1 CartPole
checkpoint restored all 38 named tensors exactly and matched its original
actor export without a checkpoint-key migration.

Native Newton RGB/asymmetric and Kit PhysX colocated PPO passed actual
collector/learner weight and log-probability checks, terminal bootstrap and GAE
oracles, learning and actor reload. The two-rank Gloo replay matched the global
minibatch reference for metrics and optimizer updates; the separate process
collectors used current weights. Single- and multi-slot CPU minibatches used
each collected transition once, including a short final minibatch. Batched
sequence-dependent actors fail before collector construction.

IPPO and MAPPO retained grouped parameter, action and target axes. The grouped
tests compared local and centralized critic dependence, terminal/truncation
targets, team rewards, and identical losses and gradients after perturbing
masked targets and advantages.

At PPO GAE preparation, a detached container copy replaced the deep rollout
clone. The 64-transition CUDA comparison (current and final `[3,128,128]`
RGB, privileged state critic) measured 25,208,320 versus 36,864 peak allocated
bytes above the input, with identical advantages and targets. Both inputs stayed
on the learner GPU. This measures preparation, not whole-job memory or throughput.
The numerical actor test kept in-place layer writes away from caller observations;
the native buffer-reuse and Newton/PPO oracles also passed. Actor/critic input
clones and copies of reused simulator output are still needed.

## Shared local-fit contract

Schema 3 distinguished `[2,7]` from `[7,2]` under reversed mapping inputs,
reordered stages, same-shape changed layers and different physical calibration.
Unordered input declarations, batch size, dataset location and unrelated
source text did not affect compatibility. The 72 focused tests covered state
roles, changed bases, nonfinite tensors and scope/version rejections.

With the same approved CartPole actor, a synthetic episodic dataset fit used
8 of 16 eligible windows in two optimizer steps; a CPU MuJoCo PPO fit used
128 fresh transitions in one rollout and four optimizer steps. Both changed
only the approved parameter. The offline result reloaded and became the
exact base of a second 128-transition live fit with a reset optimizer.
The native Isaac test and independent Isaac/MuJoCo round tests also passed.

Regenerating from the §1 SO-101 ordered recipe and exact Safetensors base
reproduced the v1 run's 2 steps, 64 of 473 windows, metrics, data hash and
result tensors bit-for-bit. The strict pipeline reader produced identical
predictions. A submitted v1 receipt was rejected before opening the dataset.
The NexuLibrary fit script builds manifests at runtime; its static fixture
test still reads the old top-level `tensors` path and needs the schema 3
path (`manifest.tensors`) and role names in that repository.

## Public Gymnasium vector replacement

On the workspace lock, `SyncVectorEnv` with autoreset disabled matched the
canonical Gym slot loop for seeded one- and three-slot CartPole, Pendulum and
CPU MuJoCo InvertedPendulum. Discrete and continuous actions, untouched slots,
terminal versus explicitly reset observations and retained buffers agreed.
An all-false mask returned the current batch in NexuML but raised in the
public vector. When the second constructor raised, the public vector left the
first slot open; NexuML closed it. Actual RGB rendering through the spectator
path rendered only slot zero; `render_frame` accepted single-slot evaluation
and rejected the three-slot training batch. No listener was needed for this
render-path check. Retain the slot loop until the replacement passes the
no-op mask, construction rollback and selected-slot rendering comparisons.

## Public TorchRL Isaac wrapper

The locked wrapper ran 16 fresh native manager/direct CartPole probes (Kit PhysX
and Newton, each with default and native autoreset, with and without a final
reader). No variant met the complete contract. Default manager mode with the
reader kept the terminal state and numerical timeout target but rejected a
requested reset outside the done mask. Native autoreset could reset that slot
but used the already-reset state for bootstrap. Default direct mode rejected
the partial reset before observing a usable transition. CPU wrapper/runtime
tests passed (254), and native keyed state/RGB and grouped IPPO recovery passed
through the current bridge. Keep the bridge until the public wrapper preserves
both final and reset observations and honors independent reset masks.

## Viser spectator replacement

The locked Newton constructor does not forward the bind host. Isaac Lab
forwards loopback by temporarily replacing Viser's global constructor.
The stock loopback server chose a different port when the requested port
was occupied; ordinary `stop()` released the unused fallback port. That
check does not establish interrupted startup or actor-safe cleanup. The
stock Isaac sidebar also registers simulation pause controls.

The current spectator passed private first-bind, exact port, occupied-port
and injected startup-failure checks. A real Chromium session exercised
training and separately opted-in replay, camera movement, reconnect,
read-only controls and cancellation with listener reuse. Headless and
viewed trajectories and training state matched. Keep the instance-local
adapter and its source qualification until the public path provides
exact private binding and the same mutation and lifecycle guarantees.

## Kit playback and Newton rendering

The locked worker passed native headless/scripted stepping, Kit cancellation,
and headless Newton camera observations including the ending scene. Single-slot
Kit evaluation emitted a decoded TensorBoard GIF through the normal CLI path.
The isolated Docker replay did not provide a decoded policy receipt. Earlier
NetBird policy playback and standalone editor decoding are separate evidence.
The patched-wheel private Kit result below verifies decoded policy motion,
cancellation and socket reuse independently of Viser.

## Ray collector placement

On the workspace lock, public actor options placed a fractional CPU worker
with its declared label and custom resource. The real borrowed-cluster tests
passed for implicit, explicit and automatic selection, selector forwarding,
and bounded partial admission. Three native GPU worker lanes passed through
checkpoint recovery and fresh export (Kit PhysX with CPU and CUDA learners,
and Newton with a CUDA learner). Local CPU collection retained its owned
runtime behavior.

Calling public `ray.init` again with `ignore_reinit_error=True` returned the
existing connection despite a conflicting explicit address. `address="auto"`
also admits `RAY_ADDRESS=local` in stock discovery. Keep the existing address
checks until public selection can reject those cases before native startup.
Public actor options validate a class at decoration/configuration time; the
current check rejects invalid options before TorchRL acquires its runtime
lease. Drop it when public preflight is available at that boundary.

## Ray synchronous publication and shutdown

Stock TorchRL and NexuML both delivered two complete eight-frame Pendulum
batches with the named time axis, actions 0 then 1, and worker versions 1
then 2. Stock exhaustion killed both workers without running the traced
environment close. The current collector closed both before actor exit;
the real learner tests also exercised failure and cancellation on borrowed
and collector-owned runtimes. Native recovery batches carried finite PPO
behavior log probabilities. Injecting a mixed version into a real two-worker
batch caused zero optimizer steps or accepted frames in Lightning.

Keep the acknowledged publication and version check: the stock iterator
stacks replies without admitting a complete single-version batch, and the
default weight protocol creates a separate rendezvous actor. Keep bounded
worker construction, admission and graceful close until the stock path
passes actionable remote failure, whole-topology timeout, worker close
before termination and actor/lease cleanup independently.

## Scheduled evaluation cache

The cache now compares an owned CPU copy of the evaluated parameters and
buffers with the current values, including same-frame writes through shared
storage. The request keeps its source state even when its process or Ray
result arrives after later training. Checkpoint restore clears prior requests
and cached results. The 127-test evaluation matrix covered parameter and
buffer changes, evaluator and seed changes, disabled evaluation, resumed
budgets, skipped requests, late results and one final event for an unchanged
policy on inline, process and Ray paths.

## Installed LeRobot storage

The maintained library now registers both native recording backends through
installed entry-point discovery. The core asks the backend for one reusable
reader per loader process. Native LeRobot was written by the public CLI in
a fresh interpreter, LeRobot Lance by the SDK, and both reopened multiple
rows with preserved task text, timestamps, split membership and typed keys.
Pickle round trips reopened the reader on demand; failed staged writes
left no published dataset. The base interpreter discovered general Lance
and both optional formats without loading LeRobot or Isaac. The former
`LeRobotBackend` imports still resolve the registered class for callers
and writer paths saved in older configs. Remove those aliases only once
the public imports and serialized factory paths can be retired.

The LeRobot, HDF5 and backend matrix passed 83 tests; the six MCAP cases
then passed with the locked MCAP extra installed. The same HDF5 and MCAP
episodes exported to both LeRobot formats and retained frame values,
task annotations and action windows. HDF5 tests also checked train-only
normalization, imitation masks, episode partitions and original timestamps.
Missing metadata, frame shards and video fail locally with network entry
points blocked. The converted reader now rejects missing Lance video
tables before native open, including when reopening an SDK export.

A small, local v3 RGB recording exercised native ACT on CPU with outbound
network calls denied. The native processor and policy loss matched the
compiled pipeline, including masking the padded action. Training and
resume changed the action head. An isolated process loaded the public
policy package and reproduced chunk actions and selected episode resets
after the recording was moved and LeRobot/Isaac imports were blocked.
The LeRobot how-to shows this dataset-independent export/reuse path.

## Public evaluation configuration

The canonical episode/media definitions are `PolicyEvaluationSpec` and
`PolicyVideoSpec`. The older Python imports remain aliases for sibling
NexuLibrary recipes and existing packages. The sibling tutorial already
uses the canonical import. The retained CartPole YAML, 32-frame checkpoint
and both policy package readers restored two evaluation episodes and
decoded the original zero-observation action. Misplaced legacy episode
fields identify `policy_evaluation` as the owner even when both blocks
were supplied. The CLI, recording bounds, zero-episode and separate
playback tests passed in the 229-case matrix.

IPPO and MAPPO no longer publish normalization options. An earlier native
IPPO checkpoint using the old disabled defaults restored and passed
continuation validation with its original task configuration. Equivalent
defaults are dropped when reading; changed values name the fixed option.
The grouped numerical and checkpoint matrix passed 104 tests.

## Campaign assertions

The acceptance inventory uses installed scenario discovery. Each discovered
RL recipe must have an explicit campaign or native-only lane; an unknown
recipe names itself in the failure. No historical archive or decorator
spelling determines present coverage. The 98-case campaign matrix exercised
the behavioral checks for changed optimizer state, checkpoint/export parity,
finite held-out scores and decoded, nonuniform recorded frames. Existing
archive paths and receipts were retained.
The spectator tests now rely on prepared CLI arguments, native lifecycle
receipts and browser assertions for the runtime behavior. The separate
Chromium sandbox guard remains. The focused campaign and spectator
checks passed 180 tests and 64 subtests.

## Reconciliation with `dev` and active changes

The remote `dev` tip `484c461e3d84309527692c64ae567c7de3524802` is an
ancestor of the candidate. The generated workspace lock is still
`ae6e53693dac4fe359311474025a7a28111bc3d4335cc86ba31d5b743d6aa7f1`.
The Isaac backend delta now distinguishes the repository's `physical-ai`
group, consumer-owned combined lock and private image profile. Its local
fit delta uses the same ordered scope and exact numeric base contract;
SO-101 application acceptance remains in NexuLibrary. The MuJoCo change
still owns its consumer/backend compatibility and benchmark comparisons.
The episodic change retains ACT/VLA/WAM and held-out task obligations, and
the robotics integration retains hardware and middleware qualification.
All four specifications validate; no acceptance checkbox in those changes
was closed.

## Integrated candidate checks

- The architecture guide now owns the shared lifecycle and dependency
  description. The task guides keep the training, scoring, recording and
  playback entry points. Documentation source checks, both rendered mounts,
  built links/assets and the invalid-content checks passed on Node 22.23.4.
  The docs browser suite passed eight cases. The installed-wheel CPU
  guide ran Pendulum and CartPole through resolve, train, export, fresh
  evaluation and exhausted-checkpoint resume. Each restored 32 frames
  and eight optimizer steps without collecting another batch. Both
  exported policies also scored two episodes each with GIF, MP4 and
  combined recording. The full public-example matrix has not rerun on
  this revision.
- The candidate built both wheels and source archives. Installed-wheel
  discovery and native storage registration passed without editable roots,
  including with native imports blocked. The wheels rebuilt from the
  source archives had identical SHA-256 digests to the original wheels.
  The isolated core-only smoke, installed library first run, and all three
  distribution tests (including wheel and editable consumer resolution) passed.
  Installed MNIST trained to step 2, resumed to 4, kept the baseline state
  and metric names, and reloaded the new exported logits exactly. A
  separately initialized run was not bit-identical to the historical
  two-step weights; no deterministic mid-epoch continuation is claimed.
  The installed schema 3 SO-101 dataset fit used the §1 base, 473 eligible
  windows, 64 consumed windows and two steps. The new tensors matched the
  baseline Safetensors exactly without importing Isaac.
- All 21 Studio browser cases passed against the packed npm distribution
  and wheel-installed API. The suite also checked installed runtime
  selection, offline fonts, and launcher shutdown. The standalone
  wheel API startup and the 194-case CLI/SDK matrix passed.
- Ruff lint/format and the full CI type check passed. The type check used
  the locked all-extras Kit-less CI profile with separate LeRobot Lance
  search paths. The combined physical profile also exposes the existing
  Arena nominal policy diagnostic; the CI profile does not select Arena.
- The CPU DDP suite passed seven cases, including recovery and fresh
  rank-zero export. The opt-in local Ray Train round trip passed. The
  WebDataset index round trip passed with the locked DALI 2.1.1 `wds2idx`.

### Public native CLI qualification

The local candidate code at `e77928a2` used workspace lock
`ae6e53693dac4fe359311474025a7a28111bc3d4335cc86ba31d5b743d6aa7f1`.
Native receipts are under `/tmp/opencode/nex212-integrated-native-recovery/`
and `/tmp/opencode/nex212-integrated-native-media-locked/`.

- **Recovery and evaluation:** The native Cartpole checkpoint test
  interrupted training, resumed the remaining budget with restored
  actor, critic and optimizer state, and resumed the exhausted budget
  without constructing a simulator. Fresh CPU package inference matched
  exactly. Fresh `nexuml evaluate` completed two native episodes from the
  256-frame export. This short run measures lifecycle, not learning quality.
  All four bounded Newton MJWarp IPPO/MAPPO cases for Pendulum and
  Handover also passed interrupted resume, exhausted resume, policy
  export and fresh replay. Their test logs are under
  `/tmp/opencode/nex212-final-native-grouped-retry/`.
  The installed CPU CartPole CLI saved an intermediate checkpoint at 40
  optimizer steps, stopped on SIGTERM, then resumed to 640 steps and
  8,192 physical frames with changed actor weights. A second resume
  collected no batches and left the completed checkpoint unchanged.
  Fresh public CLI evaluation completed both held-out episodes from
  the resumed export. The exact commands and logs are in
  `/tmp/opencode/nex212-public-ray-cli.ovReLa/cli-cpu-recovery/`.
- **Learning:** The installed-wheel `isaac-cartpole-learning-ppo` CLI
  run on RTX 4080 SUPER with Newton MJWarp completed 2,097,152 frames
  and 10,240 optimizer steps. Fresh evaluations used 32 matched seeds
  starting at 10000 and the native horizon. The untrained policy averaged
  −4.460 return and 114.66 steps with 32 early terminations. The trained
  policy averaged 4.871 return and 300 steps with zero early terminations,
  meeting the archived single-seed thresholds. `nexuml play` replayed
  120 native steps headlessly. Command lines, lock, revision, packages
  and worker provenance are in `/tmp/opencode/nex212-local-learning.1xx9im/`.
- **Media:** `nexuml evaluate` decoded the Kit PhysX Cartpole GIF and
  H.264 MP4 through the TensorBoard/MLflow path. A separate interrupted
  evaluation exited 143, cleared the simulation context and left an
  MLflow `FAILED` run without publishing a GIF. Installed-wheel headless
  `nexuml play` then completed the documented 120-step Kit PhysX command
  with a 30-frame capture limit; FFprobe decoded exactly 30 H.264 frames.
  It also wrote the GIF and playback manifest and cleared the native
  context. The receipt is in `/tmp/opencode/nex212-cli-play-record.XTsqEu/`.
- **Viser:** The fixed remote CLI fixture stopped before launching the CLI
  when run locally: its readiness files require worker-local ext4 at
  `/tmp/ray`, which is overlay in the dev container. The ordinary installed
  CLI on `0a3ad5e0` ran `train cartpole-ppo --watch 8081 -O training.total_frames=32768`
  in that same container. Firefox displayed the moving Gymnasium cart and
  pole on loopback; all seven consecutive frame pairs differed in the scene
  crop with a stationary camera. Training completed 32,768 frames and 2,560
  optimizer steps and closed the listener. Logs, images and pixel counts:
  `/tmp/opencode/nex212-viser-watch.LF8U2B/local-gym/`. The private native
  browser lifecycle checks above are separate.
  The documented IKA Ray Jobs command with `--watch 8081` also succeeded on
  the stock GPU worker. On the first run (`raysubmit_rNYRpeJ6JtdhVCNs`,
  262,144 frames), the short browser capture showed the sidebar only. On
  the full-budget repeat (`raysubmit_XyU1nDBeifTiQ5qM`, same uploaded source),
  dev-container Firefox connected via `127.0.0.1:18081` forwarded to the job
  pod's loopback port 8081. The first sample had no meshes; the next had three.
  Fourteen fixed-camera captures had distinct cart positions and all thirteen
  consecutive pairs changed in the cart-and-pole crop. Ray reported success
  with 2,097,152 frames, 10,240 optimizer steps and a policy export on this
  attempt. The server stopped and the private forward closed. Browser messages,
  screenshots, motion GIF, job ID, worker disk observations and CLI logs:
  `/tmp/opencode/nex212-viser-scene.aF5IOl/`. This is a training-viewer result;
  it does not rerun the fixed remote suite or establish held-out return.
- **WebRTC:** A private Harbor Kit job on RTX 4090 (`nex212-policy-play-xtbvm`)
  loaded the current application wheels. The headless run stepped four
  times and released both ports. The decoder received a stream during
  startup, but its scene-readiness window expired before native Cartpole
  setup completed. TCP signaling and startup video do not prove moving
  policy frames or cleanup with a client still attached. A separate RTX
  4000 Ada attempt failed before launch because the container runtime
  could not mount the NVIDIA persistence socket. No node settings changed.
  The longer RTX 4090 retry (`nex212-policy-play-6n8d4`) again completed
  headless playback and reached native WebRTC signaling, but the browser
  did not stay connected through policy-scene readiness. The Job exited
  unsuccessfully and was deleted without checking cancellation or port reuse.
  The next RTX 4090 attempt (`nex212-policy-play-fvhkr`) waited for
  the native scene before connecting. Chromium decoded moving 1920×1080
  policy video from frames 4 through 41. Headless playback had neither
  listener while running; the attached WebRTC run exited 143 on
  SIGTERM, cleared the simulation context, and closed both listeners
  before the browser disconnected. A plain TCP bind immediately after
  cancellation returned `EADDRINUSE`; actual rebinding after closed
  connections expire is a separate check.
  The occupied-port probe passed in `nex212-policy-play-j9czl`, and
  Chromium again decoded policy motion. That run also exposed an
  intermittent hang: Kit's Python update callback caught the SIGTERM
  handler's `SystemExit`, leaving playback running. The CLI's playback
  loop now defers SIGTERM during WebRTC native calls and raises exit
  143 as soon as control returns to Python. The callback regression
  failed against the earlier wheel and passed against the new wheel;
  223 focused playback and Isaac lifecycle tests passed.
  The patched wheel from `92b4626d` passed on the private RTX 4090 worker
  (`nex212-policy-play-zrbbg`). The occupied TCP port was rejected before
  Kit launch. Headless playback had neither listener while running.
  Chromium decoded moving 1920×1080 policy frames (4 through 43), then
  stayed attached while SIGTERM unwound at the Python control boundary,
  cleared the simulation context and exited 143. Both listeners closed.
  TCP sockets remained in `TIME_WAIT`; both ports could be bound again
  after 63 seconds. The Job and its decoder pod were removed.
  Logs are in `/tmp/opencode/nex212-webrtc-isolated.IlJmdA/`.
- **Stock Ray worker:** The public four-batch Cartpole command submitted
  `raysubmit_UFwGiJ1CbpE34TUw` through the documented Jobs profile.
  The stock GPU worker on `cip-gpu-1` installed the workspace lock
  into its own `/tmp/ray` environment and the job reached `SUCCEEDED`.
  A read-only check on the durable volume verified the 32,768-frame
  policy metadata, complete inference package, trainer checkpoint and
  TensorBoard event file by SHA-256. The Jobs log endpoint returned
  HTTP 500 after the worker scaled down; dependency setup snapshots
  and the durable artifact receipt were recovered separately. The public
  `nexuml evaluate --config … --device cuda:0` command submitted
  `raysubmit_Lbe52FsFMd5VXA79`, which succeeded on a replacement stock
  worker pod with Newton MJWarp at `cuda:0`. The recovered checkpoint
  records 32 optimizer steps and TensorBoard records four batches from
  8,192 to 32,768 frames. The fresh evaluation log and TensorBoard event
  confirm 32/32 episodes from source frame 32,768, mean return −3.365,
  mean length 97.56, and 32 early terminations. The four-batch smoke
  proves the remote CLI and artifact path; the separate full-budget
  comparison above supplies the learning evidence. Both Ray submissions
  used the identical source bundle and workspace lock as the local
  candidate. Receipts, resolved settings, and retrieved logs/events
  are in `/tmp/opencode/nex212-public-ray-cli.ovReLa/`.

### Public example receipts on `d0662e34`

The paths below are relative to `/tmp/opencode/nex212-public-examples.WpCgdB/`.
The installed `physical` profile and editable `ci` profile are under
`~/.local/share/opencode/nex212-validation.ySlrdT/`; the workspace lock is
the one identified above. Counts are physical environment transitions and
optimizer steps, respectively.

| Guide example | Verified output | Receipt |
| --- | --- | --- |
| RL: initial, periodic and final CartPole evaluation | 32 frames / 8 updates on CPU; both TensorBoard return series contain exactly steps 0, 16 and 32. | `schedule.log`, `schedule/` |
| RL: two CPU Ray Pendulum collectors | 32 / 8, observed CPU learner. Two additional snapshot-evaluator tests exercised worker placement and cancellation without shutting down the caller's Ray runtime. | `collector.log`, `ray-snapshots.log` |
| RL: CPU Pendulum simulator and learner with CUDA policy and rollout storage | 50,176 / 3,920; the final complete rollout crossed the requested 50,000-frame budget. | `gpu-placement.log` |
| RL: MLflow scalar and video evaluation | 1/1 Pendulum episode, 16 steps, source frame 32. FFmpeg decoded 17 distinct 256×256 frames in **each** of the GIF and MP4 artifacts. | `mlflow-eval.log`, `mlflow-logs/mlflow-artifacts/91c9a44105c743cba8d21066f2eca90d/artifacts/evaluation/` |
| RL: complete offline policy evaluation | Fresh CLI process, 3/3 episodes, seed 0, mean return 9.0. | `offline-episodes.log` |
| RL: simulator and external-system examples | Simulator and non-system ROS/CARLA selection: 70 passed, one skipped, two deselected. The skipped CUDA placement test passed separately with GPU 0 visible. Live CARLA collected, updated, evaluated and exported on a dedicated rendered server; the original actor inventory and settings matched after the test. The additional historical adapter probe used a removed import and did not pass. | `simulator-tests.log`, `gpu-simulation.log`, `carla/pytest-live.log`, `carla/{before,after-smoke}.json`, `carla.log` |
| RL: public SO-101 dataset fit, checkpoint export and fresh evaluation | Verified the pinned manifest and all 15 files (624,607,954 bytes). The installed CLI completed 64 updates on CUDA. The exported checkpoint reproduced test loss 143.4710235595703 from the fit. This is offline block stacking. | `public-manifest.json`, `public-bc-{train,export,eval}.log`, `public-bc/checkpoint-model/` |
| Isaac sensors and custom task: local resolve, train, export and evaluate | Both bounded jobs completed 32 / 8 and fresh replay completed 2/2 episodes from each package. The custom task and scripted step needed the complete asset source; the first override lacked the ground-plane USD. Packaged and external RGB processing produced correctly shaped actions with selective history reset. | `isaac-{rgb,custom}-cartpole-ppo*.log`, `sensor-step.log`, `custom-static.log`, `script-step-retry.log` |
| Isaac native configuration: vectorized headless play | 60 steps × 8 environments = 480 transitions, stopped at the requested limit. | `play-eight-retry.log` |
| Viser: trusted scenario-file training and separately opted-in evaluation | The mixed Cartpole example exported after 256 / 80; the fresh CLI replay completed 10/10 four-step episodes. The browser-motion and cleanup evidence above is separate. | `mixed-{train,eval}.log`, `/tmp/opencode/cartpole-1796845293461801480/policy/` |
| LeRobot: state reader, split views and conversion | The public converter wrote nine frames from three local episodes. The reader example, with dimensions and split IDs from the fixture, returned the same requested frame order `[1, 0]` from native v3 and converted Lance. See §6 for native writer and ACT export/action checks. | `lance-convert.log`, `reader-{state,tiny-lance}.log`, `tiny-lance/` |

The native interactive local-fit receipt in
`/tmp/opencode/nex212-local-fit-v3-native-retry/test_native_interactive_local_0/1/fit.json`
records schema 3 actor scope, 1,024 frames, eight batches and 32 optimizer
steps. The distinct SO-101 **pipeline** fit is recorded in §1 and §3.
The fixed remote Viser suite, the four 128-frame Ray grouped commands, the
remote external-processing example, and the live Gazebo pytest require
their own receipts. Earlier local grouped, headless Gazebo and viewport
results are not substitutes.

### Public Isaac guide reruns on `a838110a`

The local runs used the installed `physical` prefix above and the two edited
guides. Paths are relative to `/tmp/opencode/nex212-public-examples.WpCgdB/`.

- **RGB and custom CLI:** each resolved and trained for 32 frames / 8 optimizer
  steps, exported into its own fresh run directory and evaluated that export
  in a new process (2/2 episodes each). The custom command restored
  `epoch=0-step=4.ckpt` and finished at step 8. Receipts:
  `isaac-sensors-and-policy-state-block.log`, `custom-final-block.log`;
  `custom-partial.sha256` records the separately checked intermediate copy.
- **Python SDK and viewport:** the typed `set_horizon` declaration resolved
  against the reference environment contract (`typed-functions.log`).
  `scoped-fit-retry.log` records 32 frames / 40 optimizer steps with the
  recipe defaults; `scoped-replay-retry.log` loaded `sdk-policy/` in a fresh
  process and evaluated 2/2 episodes (mean length 39.5). The local Kit
  viewport reached 120 steps / 120 transitions and cleared `SimulationContext`
  (`local-viewport-retry.log`).
- **Built guides:** `guides-build-copy.log` records the versioned and changelog
  builds on Node 22.23.4; `guides-links.log` confirms rendered links, fragments
  and assets passed. These were local preview builds.

The following Ray jobs used `pool_gpu_workers` on a stock worker with an
RTX 4000 Ada. The uploaded implementation digest was
`bd12300de0f74932d10f90dda588d700b501c2fc8ba5e8528657e47229fb0d15`.
Each receipt below names its attempt directory. The private stage logs were
read back from the `ray-data` PVC and SHA-256 checked against that receipt;
the matching digests are in `<case>/stages/digests.json`. All listed stages
reported cleanup.

| Case directory | Ray job and submitter revision | Verified result |
| --- | --- | --- |
| `isaac-pendulum-ippo` | `a7f1601ba9544bbfa8bee8f114facf3c`, clean `d0662e34` | 128 frames / 32 optimizer steps, two actors and both IPPO critics changed after resume; fresh evaluation 2/2 episodes; six stage hashes matched. |
| `isaac-pendulum-mappo` | `5d2231770ef142c9ba615303f6bf753b`, dirty `a838110a` | 128 / 24, two actors and the central critic changed after resume; fresh evaluation 2/2; six hashes matched. |
| `remote-external` | `9cc729216ea6474782b9bb8f4b51703a`, clean `a838110a` | Mixed Cartpole with external processing: 1,024 / 160, changed actor, fresh evaluation 2/2 four-step episodes; six hashes matched. |
| `remote-viewer` | `6783d815ff5c4f709ff1dec401dfbfca`, clean `d0662e34` | Fixed native viewer suite: **8 passed in 356.87 s**, no skips (`stages/native-viewer.log`); both the driver and suite log hashes matched. |

### Gazebo production transport

The documented `-m requires_system` command ran
`test_headless_gazebo_production_transport_controls_robot`: **1 passed,
12 deselected in 9.11 s**. It reset the two simulated joints, observed movement
to the `[0.5, -0.5]` target, checked the simulator was still running, and ran
the 16-frame PPO scenario with a positive optimizer step count and a policy
evaluation result. The first run exposed the fixture's reset service before
the controllers were ready and timed out. The passing run delayed service
registration; it used the same transport, test and assertions.

Receipts under `/tmp/opencode/nex212-public-examples.WpCgdB/gazebo/`:
`pod-wheels.log` records both installed wheel hashes and the first failure;
`pod-{test-ready,ready-simulation}.log` records the successful retry and
controller activation. The task-owned `nex212-gazebo-test-7j79l` Job ran the
`d0662e34` source bundle, project lock `ae6e5369…`, and the two-joint
RoboStack lock `405d567e3fddf5ff2b6a1006ab2cb4db1f11c38fa87dc61e3dbdbe724840c136`.
The non-editable wheels and `rclpy` shared the locked Python 3.12 ABI;
the isolated ROS domain used loopback discovery and no hardware.
The Job was removed after retrieval. The revised guide built on Node 22.23.4;
`gazebo-docs-build-final.log` and `gazebo-docs-links.log` in the parent
evidence directory cover both preview targets and their links, fragments and assets.

### Offline recording guide on the installed physical profile

The CPU reader suite completed **72 tests without skips** in 53.34 s
(`public-reader-suite.log`). The documented `nexuml export-dataset
--scenario-file recording.py` command wrote separate native LeRobot and
LeRobot Lance outputs from the suite's raw nine-frame recording. Reopening
both preserved all three split memberships and source episode order 2, 0, 1.
All nine action, state, depth and decoded image pairs matched between formats
(image tolerance 2/255). Receipts: `recording-lerobot.log`,
`recording-lerobot_lance.log`, and `recording-compare.log` under the same
public-example evidence directory.

### Public guide verification on `9c5dfa3e`

Paths below are relative to `/tmp/opencode/nex212-public-examples.WpCgdB/`.
Local runs used the installed `physical` prefix; Ray Jobs used the project
lock on stock GPU workers. The grouped receipts identify their own submitter
revisions. These checks cover documented workflows, not private SO-101 tasks.

- **Handover:** On RTX 4070, MAPPO `95b1c38e973740d3b944ba29a71cc068`
  (dirty `a838110a`) and IPPO `14287e3aced74d8d93679484fde5b3b9`
  (clean `9c5dfa3e`) used implementation digest `bd12300d…` above.
  Both resumed to 128 frames, changed the shared `hand_actor` and every
  owned critic, and scored 2/2 episodes. MAPPO reached 16 optimizer steps
  with one central critic; IPPO reached 24 with two critics. All six stage
  logs per job matched their SHA-256 receipts and all stages reported
  cleanup (`isaac-handover-{mappo,ippo}-separate/`). Initial IPPO job
  `5058d14442d24e16806557a0b3111fa8` failed reading an empty intermediate
  checkpoint; the successful independent attempt did not reuse that file.
  The read-only receipt Job was removed after retrieval (`receipt-reader-cleanup.log`).
- **Offline SO-101 pipeline handoff:** 10,528 eligible training windows in
  40 episodes; the CPU fit consumed 1,600 windows in 50 optimizer steps.
  Base `fec1e48ae2d54463fae4d95dcf32c6d9da3ed0771ff05243249b177f677a5a4f`;
  both finite named tensors reloaded from Safetensors with the returned digest
  `e06ea1651a37b9fa5839f3fef9703e47a0464125803f69fb34f8dabdd1a9d672`
  (`handoff-50.log`, `handoff-reload.log`). This is separate from the
  1,024-frame actor-scope fit and from closed-loop evaluation.
- **ACT and declarations:** With its recording available, the restored
  native ACT session exported the complete policy. With the recording
  unavailable again, the guide's loaded policy produced the native reference
  first action `[12.0, 20.987564086914062]` (`act-handoff-restored.log`).
  `declarations.log` covers execution of the physical-contract, grouped
  authoring and scenario-reference declarations, including five named joints,
  sequence-shaped input and the 64-frame Pendulum MAPPO configuration.
- **Ray playback:** CLI `raysubmit_uXieXTkXDEysC5uJ` and SDK
  `raysubmit_N1PPk3whuEnmMFAz` each reported `SUCCEEDED`. Each matching
  worker log shows `Playback complete: 8 steps, 8 transitions, 0 episodes
  (step_limit).` The input was the durable Newton policy from the remote
  Cartpole smoke. See `ray-play-follow/{cli,sdk}.{status.json,worker.log}`.
  The CLI status/log snapshots also worked while the CLI worker was alive.
  A later SDK log request timed out after worker removal; its earlier
  retained output, rather than terminal status alone, proves playback.
- **Evaluation and tracking:** Direct CPU SDK replay scored 3/3 episodes
  with mean return 9.0 (`offline-sdk.log`). The Ray SDK scheduled separate
  CPU evaluators at frames 0 and 32 with `evaluation_cpu: 1`; the caller's
  Ray runtime stayed initialized (`ray-snapshot-sdk-retry.log`). The local
  TensorBoard endpoint served `eval/rl/return_mean` from the saved runs
  (`tensorboard-serve.log`, `tensorboard-view.json`).
- **Viser:** The portable relative-path CLI example trained 256 frames /
  80 optimizer steps and replayed its export for 10/10 episodes. Direct SDK
  replay completed 10/10 four-step episodes and stopped the server
  (`relative-viewer-{fit,eval}.log`, `viser-sdk.log`). The documented local
  browser lifecycle test passed in 226.11 s (`browser-guide.log`); this was
  not the similarly named fixed remote CLI fixture. The constructor-safety
  suite passed all 19 cases (`constructor-guide.log`).
- **Portable commands and built guides:** The fresh temporary-directory
  CPU command completed both Pendulum and CartPole fits, exports, evaluations
  and exhausted resumes (32 frames / eight steps each; `portable-cpu.log`).
  The documented Cartpole submission-profile test passed
  (`portable-cartpole-submit.log`). The versioned and changelog previews
  built on Node 22.23.4, eight browser tests passed, and the rendered link,
  fragment and asset check passed (`public-final-browser.log`,
  `public-final-built-links.log`).

### Final placement, scheduling and access checks

On `0e1b32e8`, using the same installed physical profile and evidence directory:

| Documented configuration | Observed result | Receipt |
| --- | --- | --- |
| Kit launcher, default `isaac-cartpole-ppo` | 50,176 frames / 3,920 optimizer steps on `cuda:0`; native simulation context cleared. | `documented-default-physx.log` |
| Ray Core, one PhysX GPU collector and a CPU learner | Two environments, GPU inference, CPU rollout storage; 32 frames / eight steps. Worker reported Kit PhysX; the caller retained its cluster. | `documented-physx-collector.log` |
| Ray Core, CPU rollout with a worker label and resource | `address: auto`, `role: cpu-rollout` and `rollout: 1` completed 32 frames / eight steps on CPU. The CUDA-learner test separately verified that both CPU workers received the learner's weights after each update. | `documented-labelled-collector.log`, `documented-cuda-learner.log` |
| Fresh process evaluators | Blocking CPU scored frames 0, 16, 32; `skip_if_busy` scored 0 and 32. The CPU Pendulum learner with CUDA evaluation scored all three snapshots in separate `cuda:0` processes. FFprobe decoded nine frames from each MP4. | `documented-process-{blocking,skip_if_busy,cuda}.log`, `guide-process-reports.json` |

The KubeRay commands now take the operator's namespace and worker group.
`portable-ray-pods.log` records worker discovery; the live forwarding and
motion evidence remains the full-budget Viser run above. A separate local
OpenSSH forward served the actual Viser UI during a 256-frame fit
(`classic-viewer-forward-retry.log`): both endpoints were loopback and the
client used a distinct local port. This checks SSH transport, not remote
policy quality. The final guide sources matched the built copy. Both preview
targets, all eight browser cases and the link/fragment/asset check passed
(`public-portable-browser.log`, `public-portable-built-links.log`).
