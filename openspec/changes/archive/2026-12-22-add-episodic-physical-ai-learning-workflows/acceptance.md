# Episodic learning acceptance ledger

## Current merge decision

**Hold pending operator readiness.** Ten of the twelve [readiness tasks](tasks.md#14-software-readiness)
are complete. The laptop check (§15.4) and unaided second-operator walkthrough
(§15.6) are open. The original 28 open tasks and the
[D9 quality protocol](design.md#d9-what-counts-as-a-working-scenario) are separate.

The historical entries preserve their original counts and findings. The
[original merge-review CI run](https://github.com/NexuFed/NexuML/actions/runs/50013135980)
passed static analysis and Isaac but failed both Studio installation jobs.

### Named CLI run handoff

The CLI binds typed parameters before scenario construction. Joint reach
resolved PPO/SAC/TD3 with 1,024/256/256 collection frames per batch. ACT
resolved the explicitly supplied absolute path with the converter's train
`0–2` and test `3–4` partitions. Simulated capture and conversion ran as
separate commands: three train recordings with a private Viser listener on
loopback `18081`, and two test recordings. Conversion printed the published
LeRobot and Lance roots and counts.

Named joint PPO resumed from 1,024 to 2,048 frames (80 to 160 updates).
ACT on the existing lift cohort resumed from 8 to 16 updates. Each preserved
the initial policy, wrote a distinct continuation export, and ran three
paced Viser episodes and a separate Arena development score. Both bounded
scores were 0/3 (joint `060c3347e0d74a129e0f001109775b9e`, ACT
`3fbe757cd4b54220ad1d299eb7f2197e`), unrelated to prior learned-policy
results. The local verification root is `/tmp/opencode/robotics-d11.iRnBtG`.
Resume logs a child MLflow run linked to the checkpoint's run ID, so a
changed budget does not rewrite the parent's immutable parameters.

Regression checks cover default and custom relative TensorBoard paths,
absolute paths and remote MLflow URI preservation, a concurrent run claim,
CLI resume and package integrity, and worker-side recipe staging and literal
parameters in the existing Ray Jobs transport. The pinned SmolVLA and
SmolVLM snapshots resolved in offline mode from the real Hub cache layout;
tests exercise missing assets, the opt-in fetch boundary and digest
mismatches without downloading the large weights.

Independent review found that Lightning subprocess ranks could claim the
same directory and that Ray Train would have checked the submitter's
filesystem. A two-rank CPU CLI fit and resume (6 → 12 optimizer steps)
confirmed one owner, an intact original policy, a distinct resumed policy,
and one MLflow run per launch with the continuation linked to its parent.
Direct Ray Train rejects named runs and retains its existing storage
configuration. A supervised CPU fit also wrote real TensorBoard events
under its custom relative directory inside the run folder.

The independent follow-up found no material issues in the named-run
ownership, resume, worker-side recipe staging, model input handling, or
tutorial changes. The hosted static failure at `64cdedd8` was confined to
optional values in two test modules; `a0c0975b` adds explicit assertions and
[passed hosted static checks](https://github.com/NexuFed/NexuML/actions/runs/50399624502).
The final local checks passed 309 affected NexuML tests and 45 subtests,
336 NexuLibrary tests (321 robotics; 23 skipped), and 31 tests against an isolated
install of the built tutorial wheel. The shared lock is unchanged.

[Hosted CI at `57d5f6c9`](https://github.com/NexuFed/NexuML/actions/runs/50401383280)
passed static, Isaac, RL, docs, and the Studio build. The same ten
train and export lifecycle cases failed on Python 3.12–3.14. The follow-up
keeps unnamed exports on the original restoration path and covers named
policy-only restoration separately. Train lifecycle tests accept the
loader's typed-input keywords and still assert scope and cleanup order.
The affected local regression selection passed 275 tests.

[Hosted CI at `2c0b10fe`](https://github.com/NexuFed/NexuML/actions/runs/50410644264)
passed all 14 jobs, including both Studio installation modes, native Isaac,
packaging and Python 3.12–3.14. Subsequent commits for the ika operator
handoff change documentation only; the worker run and human receipts are
tracked below.

The freshly converted five-episode dataset was also used directly by ACT:
8 → 16 optimizer steps, with no Isaac imports in the instrumented resume,
three paced Viser episodes, and a separate 0/3 Arena score on starts 166–168.
The [development receipts](#operator-receipts) below remain the source for
previously successful exports. These bounded named-run receipts are under
`/mnt/juicefs/NexuML/experiments/robotics-d11.hlfZOo`. Package digests match
both `source_package.json` and `evaluation-episodes.json`.

| Named-run verification | Actual fit and development score | MLflow evaluation run |
|---|---|---|
| SO-101 ACT, fresh conversion | 8 → 16 steps; 0/3 | `752d90811b4b4e7e9d0f556d19253162` |
| SO-101 SAC | 2,048 frames, 96 optimizer steps; 0/3 | `62d5923714d44404850ca2785c015d75` |
| SO-101 TD3 | 2,048 frames, 48 optimizer steps; 0/3 | `cbb56291be794a8899c668aaa80f020e` |
| SO-101 visual PPO from scratch | 4,096 frames, 64 optimizer steps; 0/3 | `f5b7b288704f4f03abfdd7ce4a21df21` |
| SO-101 Diffusion | 8 steps; 0/3. First scoring attempt timed out; retry completed all three starts. | `55213fc561964d7eabbb44a7e4ec0d23` |
| SO-101 SmolVLA, fresh conversion | 2 steps, no Isaac imports in fitting; 0/3 on starts 166–168. | `39766fb187114942b468828f2dd07534` |
| G1 velocity PPO | 4,096 frames, 64 optimizer steps; three falls on starts 11000–11002. Mean trajectory error: 0.745 m/s linear, 2.502 rad/s yaw. | `07694c8cde6543aa84da206ee95b1774` |

The first SmolVLA fit wrote a step-2 checkpoint but timed out during export.
The first standalone export then exposed an Isaac source dependency in its
packaged actor. The adapter now exports directly from the fitted module or
from an explicit checkpoint and keeps training-only imports outside the
actor's package graph. The corrected fit used both staged snapshots with Hub
offline mode enabled and exported in the normal training command. A separate
`nexuml export` from `last.ckpt` matched its serialized model and action
adapter digests, interaction contract and MLflow training run
(`e3da6d67dada462b89e9bab51164b5ac`). The fitted policy package SHA-256 is
`1f64d684f926eecac296fdf4b4f8ca78a0531b1fac471c542f0f5092e5fd50cf`.
The separately reloaded packages matched exactly on instruction tokens,
attention mask, state and action normalization buffers, and six decoded
control ticks spanning a replan (horizon 50, stride four). The CPU probe
used observation seed 91 and sampler seed 73 and imported no Isaac runtime.
See `smolvla-live/processor-action-parity.log` in the named-run receipts.

The G1 run used the same staged 29-DoF USD as the earlier reference
(`a7a2bab76981d19a1d76adecdfffec9b52afa34df9ba8e288ccedf410d3ce6bd`).
The CLI rejected a missing USD and missing SmolVLA snapshots before claiming
either run directory. The fitted G1 and SmolVLA packages each played three
complete paced episodes in separate loopback Viser processes at seed 91.
These results check the CLI handoff and preserve the failures; they do not
supersede the prior scores or change D9.

### HDF5 to LeRobot through the NexuML CLI

The separated-lift collector wrote new HDF5 files for training starts
1000–1002 and test starts 9100–9101, with a loopback viewer during training
capture. `nexuml export-dataset` took those exact files through the maintained
`pick_lift_spaced/dataset.py` recipe. Separate `lerobot` and `lerobot_lance`
outputs both reported three train and two test episodes and retained `so101`
embodiment metadata and the 20 Hz sample rate. Passing the same file for
both inputs failed without creating an output.

The finalized Lance path printed by the CLI went directly into a named ACT
fit launched from another directory. The fit completed eight optimizer
steps and exported a policy. Import profiling showed no Isaac imports in
conversion or fitting. That export played three separate paced Viser
episodes and scored 0/3 on Arena starts 166–168. Both MLflow records match
the package digest (`f635e3d1…`, run `5498bff4dbff4efbb01591317276f655`).
Recordings, dataset manifests and command logs are in
`/mnt/juicefs/NexuML/experiments/typed-dataset-handoff.jAw1Rv`.
This checks the handoff in the locked runtime without making a new
learned-quality or clean-host installation claim.

### Studio wheel installation

NexuML `cf2f1df2` changes the smoke install to the published `studio` extra.
Twelve local Studio packaging checks passed, including validation against
`pyproject.toml`. Independently built core and public-library wheels passed
`scripts/studio-test-runtime.py` in both fresh `tool` and `project` modes.
Each started its installed API, answered the authenticated runtime handshake,
and completed shutdown. Both hosted installation modes repeated the isolated
runtime check and passed 21 packaged browser tests apiece. Local logs and
wheel digests are in `merge-readiness/studio` beside the qualification archive.

### Operator receipts

The [private quickstart](https://github.com/NexuFed/NexuLibrary/blob/cleanup/nex-212-library-configs/configs/robotics/README.md)
and [tutorial](https://github.com/NexuFed/NexuMLTutorial/blob/e97e183/tutorials/13_so101_arena_policy.md)
describe distinct playback and evaluation starts. Raw commands, logs,
resolved scenarios, checkpoints and package hashes are retained under the
NexuLibrary [handoff evidence directory](https://github.com/NexuFed/NexuLibrary/blob/cleanup/nex-212-library-configs/reports/robotics/implementation-handoff-checks.md),
in `merge-readiness`. All new arm scores use development starts 166–168.
Playback uses seed 91.

The NexuCluster worker trained and resumed the continuous reach policy:
32,768 → 262,144 frames and 2,560 → 20,480 optimizer steps. The private
GPU worker installed the unchanged Physical AI lock plus the compatible
private wheel. The matching package (`ec8b7dee…`) gave three successes
in both the [headless and watched checks](viewing-results.md#merge-readiness-compatibility-checks).
MLflow IDs: `c960f4e40dbf430d8db43e6fd767140b` and
`8dbb2135c87a4e7ea0f6a61fc42964a7`. Reconstructing the saved worker config
under conflicting SO-101/G1 shell selectors also gave 3/3
(`351d9310102d450d867046ed07f74aff`).

The package, `source_package.json`, `evaluation-episodes.json` and all six
native condition records passed checksum verification after worker deletion.
Downloads by the original run IDs from the recovered SQLite copies matched
the pre-deletion downloads byte for byte. The original databases and the
copies with rebased artifact paths are both retained.
The [viewing report](viewing-results.md#merge-readiness-compatibility-checks)
records browser reconnect and port reuse. Playback and scoring used
different processes; watched scoring matched native reach metrics and
episode lengths. Laptop and unaided second-operator checks remain open.

The separate G1 native score (`308ee7762cd74d1a9594cff030f486ef`,
package `f0b3380a…`) reported one fall on 11000–11002. Mean per-episode
trajectory errors were 0.744 m/s linear and 2.738 rad/s yaw. The G1 fit
resumed 64 → 128 updates and Viser played three complete episodes. The
offline Diffusion receipt (`e8c6c2c5c40c4cdc894cd9bea721b2ab`, `32b908ff…`)
resumed 8 → 16 steps without Isaac imports, scored 0/3 and played three
episodes. Its MLflow download retained three Arena condition records and
the first condition's front and wrist MP4s. SmolVLA likewise resumed
8 → 16 steps without Isaac imports, exported/reloaded its native adapter,
scored 0/3 and played three complete episodes. Its MLflow run is
`4bb75009eeba40108232caed25ddf31f`, package `a1ad1d0f…`; the retrieved
front and wrist media cover the first condition.

The fresh RGB lift collection retained all five attempts: training
1000–1002 (`8cb3a95b…`) and test 9100–9101 (`c8ade3a5…`), all scripted
successes. Both LeRobot and Lance exports were produced. The tiny ACT fit
resumed 8 → 16 steps, played three episodes and scored 0/3
(`4d9ac71c458a4e1bab3df2789e256ecc`). The earlier measured ACT lift
qualification is separate. The public CartPole tutorial independently
trained/resumed 16 → 24 steps, exported, scored two episodes and played
eight complete resets.
The typed CartPole recipe independently repeated the 16 → 24 update
continuation and export with a stale experiment environment variable set.

The visual PPO smoke initially failed at allocation because the observation
builder discarded its native action verifier. The corrected builder retains
the verifier. A separate seed-17 historical re-export matched the original
checkpoint, all policy tensors and deterministic probe commands exactly,
declared the verified full-range binary action mapping and scored 2/3
(`259141ba55c644b9b3e2467f9c6c32fa`, package `cc60dd2e…`), and all three
separate Viser playback episodes reached the native lift predicate. The
fresh corrected visual fit changed weights and resumed 512 → 4,096 optimizer
steps; its 0/3 score is recorded under `cd65561686b6489596b105f3c3b0c534`.
The original ACT overlap package `467518971c4e432f…` reloaded under
conflicting selectors and scored 3/3 (`0e9e1522ecff45aca9103fcc2baafd9d`).
The same package lifted in two of three Viser playback episodes
(52 and 53 ticks; one 120-tick truncation).
The older visual policy's
missing mapping remains a compatibility error against the new contract.
An earlier off-policy smoke command replaced both the `sac` default and PPO
branches while generating its scenario. Its resolved learner was PPO. The
fit and interrupted resume are retained as a failed setup attempt, not SAC
evidence.

| Workflow | Fresh train → resumed optimizer steps | Fresh independent outcome (three episodes) | Positive package: separate Viser success / independent success |
|---|---:|---|---|
| SO-101 joint PPO | 2,560 → 20,480 | 3/3, `ac6300e2367848aab254dc19ed8ffb77` | 3/3 and 3/3 from the same fresh local package |
| SO-101 joint SAC | 2,976 → 6,048 | 0/3, `a58e9e213f2141e6beb4429caaff4728` | 3/3 and 3/3, `39bec49f…`, `e2ed98caeeb140b0be4db6a7be33bc3c` |
| SO-101 joint TD3 | 1,488 → 3,024 | 0/3, `4d567a6136e246f983e05e962f894b0b` | 3/3 and 3/3, `f0aa5433…`, `b299d0fcb73647a492d79d8d966fa3c3` |
| SO-101 visual PPO lift | 512 → 4,096 | 0/3, `cd65561686b6489596b105f3c3b0c534` | 3/3 and 2/3, verified re-export `cc60dd2e…` |
| SO-101 ACT lift | 8 → 16 | 0/3, `4d9ac71c458a4e1bab3df2789e256ecc` | 2/3 and 3/3, original overlap package `46751897…` |
| SO-101 Diffusion lift | 8 → 16 | 0/3, `e8c6c2c5c40c4cdc894cd9bea721b2ab` | Bounded workflow check |
| SO-101 SmolVLA lift | 8 → 16 | 0/3, `4bb75009eeba40108232caed25ddf31f` | Bounded workflow check |
| G1 velocity PPO | 64 → 128 | One fall; native tracking, `308ee7762cd74d1a9594cff030f486ef` | Bounded workflow check |

Every fresh package played at least three complete paced episodes. The
positive SAC and TD3 checks used the previously resumed seed-17 packages at
524,288 frames and their exact checkpoint tensors; `cluster-offpolicy`
includes the recorded run and the checkpoint/package comparison. Evaluation
used development conditions for all five positive checks. The short fits
show that the lifecycle runs. Use the existing
[learned qualification reports](https://github.com/NexuFed/NexuLibrary/blob/8c69afe/reports/robotics/so101/curriculum-controls.md)
for success at the longer training budgets; the bounded outcomes do not
reproduce those success rates.

The [private handoff](https://github.com/NexuFed/NexuLibrary/blob/d379007/reports/robotics/implementation-handoff-checks.md#merge-readiness-receipts-december-17)
indexes the archived tracking copies and checksums. Downloads by original run
ID matched all twelve reports and source records, 33 Arena episode files, and
eight camera MP4s byte-for-byte. The digests of the twelve actual packages
matched their reports. G1 has native metrics and per-episode results in its
generic evaluation report. The verified historical ACT package is archived
at `merge-readiness/known-packages/act/policy/` for the operator walkthrough.

The local Python 3.12 execution and packaging suite passed 1,209 tests
and 605 subtests (nine skipped). NexuLibrary's CI test selection passed
322 tests (23 skipped). Its static comparison dropped from 744 to 412
diagnostics with no new error messages. NexuMLTutorial passed 31 tests on the
typed recipe; `326a193` also fixes the Ray tutorial's output path. Wheels for all
three repositories and the public library built successfully; the workspace
lock hash remains `e6802d920da1f99e07b836acc9952ec796f70abdc78e13ea796e95a86e2c3fc2`.
The [hosted source run at `f702a01f`](https://github.com/NexuFed/NexuML/actions/runs/50046859946)
passed all 14 jobs, including static, native Isaac, RL, docs, release
identity, packaging, and both Studio modes. Python 3.12 passed 3,729 tests
(207 skipped); 3.13 and 3.14 each passed 3,665 (271 skipped). The raw job
receipts are in `merge-readiness/validation/hosted-final.json` and the
`hosted-f702a01f-job-*.log` files.
All 19 local Viser system probes passed across two runs: the five that
initially hit the 4 GiB disk floor passed after sufficient space returned.
The broad local run on JuiceFS included failures from the removed Viser
fixture argument, filesystem behavior and optional dependency differences.
The spectator mock now follows the new signature. The execution/packaging
rerun and the API cases passed on local scratch. The DALI test now opts into
its dependency, and the registry test checks the built-in modules without
rejecting private extensions. The final focused run passed 268 tests and
skipped only the DALI case in the Physical AI environment.
The subsequent broad local run with temporary shared-memory scratch did
not complete within one hour. A rerun of the guard, public workflow, S3
WebDataset and registry cases on local disk passed 96 tests and 96 subtests
(one skip). The hosted Python 3.12 regression passed under its own locked
test profile.

### Additional review follow-up

The [additional review fixes](merge-review.md#additional-readiness-review)
keep suite construction independent and exported action windows
authoritative. Repeated manipulation suite selection preserves exact starts
and budgets. The joint and camera lift walkthroughs use checked-in recipes
directly. The quickstart's reference table identifies the successful
budgets, demonstrations or teacher/parent policies separately from the
bounded fits and archived playback runs.

The affected NexuML playback, scoring and runtime tests passed 275 cases,
including rejection of late action-window overrides. NexuLibrary passed
329 tests (23 skipped) and its CI lint selection. Typing reported 406
diagnostics versus 412 before the follow-up, with no new errors.
NexuMLTutorial passed 31 tests after installation. The joint and ACT
commands are in the [verified quickstart](https://github.com/NexuFed/NexuLibrary/blob/7694225/configs/robotics/README.md).
[Hosted CI at `8ed87622`](https://github.com/NexuFed/NexuML/actions/runs/50172956065)
passed all 14 jobs, including Python 3.12–3.14, native Isaac, packaging,
and both Studio installation modes.

The [clean-worker receipts](https://github.com/NexuFed/NexuLibrary/blob/7694225/reports/robotics/implementation-handoff-checks.md#additional-review-maintained-ppo-and-act-recipes)
verify fit, resume, export, paced playback, and scoring from the maintained
files. Bounded joint PPO resumed 160 → 320 optimizer steps; ACT resumed
8 → 16 using the existing video launcher after the plain ACT command on
the first worker lacked shared FFmpeg. Each bounded fit played three
episodes and scored 0/3 independently. The archived joint reference
scored 3/3 watched. The archived ACT reference scored 3/3 both headless and
watched on identical starts and poses, with one extra watched tick on
start 168. This is outcome parity for those starts; exact ACT trajectory
parity was not established.

### Recipe layout cleanup

[NexuLibrary `18360ff`](https://github.com/NexuFed/NexuLibrary/commit/18360ff)
uses robot/task recipe folders and one cube-stack starter artifact.
The joint-reach task source remains byte-for-byte identical to the earlier
verified revision: the archived step-320 trainer checkpoint rejected a changed
source digest and restored its policy when the original source was retained.
The archived joint PPO, visual PPO and ACT packages also reloaded. NexuLibrary
passed 314 robotics tests (23 skips), and the 39 focused reach and Arena tests
passed after restoring the original task source.

### Remaining human checks

On the ika cluster, complete the [quickstart](https://github.com/NexuFed/NexuLibrary/blob/cleanup/nex-212-library-configs/configs/robotics/README.md)
from clean checkouts on an allocated GPU worker with persistent run storage.
Use separate run directories for continuous joint PPO and separated camera ACT:
follow [joint PPO](https://github.com/NexuFed/NexuLibrary/blob/cleanup/nex-212-library-configs/configs/robotics/EXPERIMENTS.md#joint-reach-ppo)
or [capture and conversion](https://github.com/NexuFed/NexuLibrary/blob/cleanup/nex-212-library-configs/configs/robotics/EXPERIMENTS.md#make-the-cube-lift-dataset)
then [camera ACT](https://github.com/NexuFed/NexuLibrary/blob/cleanup/nex-212-library-configs/configs/robotics/EXPERIMENTS.md#cube-lift-act).
For Lance RGB, use a worker that provides the
[shared FFmpeg and CUDA runtime libraries](../../../../docs/src/content/docs/how-to/lerobot-data.mdx#read-a-converted-lance-dataset).
Resume and use the new policy directory printed by the CLI. Keep the
bounded fit and any archived successful ACT demonstration in separate receipts.

On the worker, with `CLI`, `POLICY`, `EVAL` and `RUN` from the quickstart:

```bash
"$CLI" play "$POLICY" --scenario-file "$EVAL" --param suite=development \
  --viewer viser --real-time --seed 91 --device cuda:0
```

On the laptop, set `POD` to your allocated worker's pod name in `rglitza`.
After `Viser host:` appears, use the approved ika context (`local` in the
current kubeconfig):

```bash
kubectl --context local -n rglitza port-forward --address 127.0.0.1 "pod/$POD" 8081:8081
```

Open <http://127.0.0.1:8081>. Watch several whole episodes and resets.
Close and reopen the tab, then interrupt the forwarding terminal and
reconnect with the same command while playback is still running. Stop
playback with Ctrl+C in the worker terminal. On the worker,
`ss -H -ltn 'sport = :8081'` should now show no listener. Then run both
scores on the worker, reconnecting from the laptop when the watched
listener starts on the same port.

```bash
"$CLI" evaluate "$POLICY" --scenario-file "$EVAL" --param suite=development \
  --run-dir "$RUN" --device cuda:0
"$CLI" evaluate "$POLICY" --scenario-file "$EVAL" --param suite=development \
  --run-dir "$RUN" --device cuda:0 --watch 8081
```

`--run-dir` selects an existing named fit. For an archived policy without its
named run, score from a new results directory, omit `--run-dir`, and use
that directory as `RUN` for MLflow retrieval.

Save both printed **MLflow evaluation run** IDs. Use the
[artifact download commands](https://github.com/NexuFed/NexuLibrary/blob/cleanup/nex-212-library-configs/configs/robotics/README.md#remote-viewing-and-results)
on the mounted run directory. Set `HEADLESS` and `WATCHED` to the two
downloaded `evaluation-episodes.json` paths and check the package and
per-start outcomes:

```bash
"$VENV/bin/python" - "$POLICY/pipeline.package" "$HEADLESS" "$WATCHED" <<'PY'
import hashlib
import json
import sys
from pathlib import Path

with Path(sys.argv[1]).open("rb") as package:
    digest = hashlib.file_digest(package, "sha256").hexdigest()

headless, watched = (json.loads(Path(path).read_text()) for path in sys.argv[2:])
for report in (headless, watched):
    assert report["source_package_sha256"] == digest, "Different policy packages"
    assert report["completed_episodes"] == report["requested_episodes"] == 3
    assert [row["seed"] for row in report["episodes"]] == [166, 167, 168]
for field in ("suite", "suite_revision"):
    assert headless[field] == watched[field], field
for left, right in zip(headless["episodes"], watched["episodes"], strict=True):
    for field in ("condition", "seed", "success"):
        assert left[field] == right[field], (left["seed"], field)
    print(f"Start {left['seed']}: success={left['success']}; "
          f"ticks {left['episode_length']} headless / {right['episode_length']} watched")
PY
```

Keep the native episode records and note any difference in durations or
task metrics. Record the branch revisions, checkpoint and package, laptop
route, behaviors observed, reconnect/stop/port reuse, outcomes, and any
confusing steps. For §15.6, a second operator follows the published
quickstart for both recipes without coaching and records their own results.
Automation has not supplied either human receipt.

The comparison command passed on the retained joint PPO and ACT report
pairs and rejected a copy with a changed per-start success. The ACT reports
still show the one-tick difference on start 168.

#### Joint playback review follow-up

[NexuLibrary `a3a23f0`](https://github.com/NexuFed/NexuLibrary/commit/a3a23f0)
restores continuous goals in the development playback recipe. On the local
GPU, the archived joint PPO package (`ec8b7dee…`) completed three paced
Viser episodes at seed 91. Separate headless and watched Arena scores
each succeeded on all three starts (166–168). Downloaded reports and six
native condition files from MLflow runs `4c309dfdbaeb48119548e4d5da14ff76`
and `3d334f81a3c24e309ee1d7c4f2db9fe1`. Package identity, native start/goal
positions, final errors and ticks (10/10/9) match. Viser released port
8081 after playback and scoring. Logs, package and recipe hashes, and
downloads are under
`/mnt/juicefs/NexuML/experiments/continuous-playback-review.uHczgc`.
This verifies the recipe fix locally; the private laptop route and the
second operator remain open.

#### Ika worker preparation

The private ika API is reachable and the `rglitza` namespace allows pod
port-forwarding. Staged clean NexuML `2c0b10fe` and NexuLibrary `2ce7c02`
source snapshots on the workstation's shared volume. The existing editor
stayed running. The separate Job `nexuml-ika-readiness-1219223843`
failed before Python started: its NVIDIA runtime could not mount
`/run/nvidia-persistenced/socket`. The RTX 4090 alternative could not schedule.
`nexuml-ika-readiness-1219223843-retry` reached an RTX 4000 Ada on
driver 580.126.20. The clean workspace sync stopped before training:
the editor image disables Python downloads, and the fresh environment
could not discover a base Python 3.12 interpreter. Follow-up Job
`nexuml-ika-readiness-1219234511` explicitly provisions uv-managed Python
3.12 in worker-local scratch before the normal locked sync. It uses
clean snapshots of NexuML `5bd590c5` and NexuLibrary `88a2b4f` and writes
under `/mnt/persistent/nexuml/isaac-workstation/runs/<job-name>`.
The bounded script runs joint PPO and camera ACT lift, with paced Viser
and separate headless and watched scoring. This is worker preparation;
it supplies neither human receipt.

`nexuml-ika-readiness-1219234511` scheduled on `cip-gpu-4` and attached
its volume, then hit the 75-minute Job deadline while the Harbor image
was still pulling. The container never started. Follow-up Job
`nexuml-ika-readiness-1220010409` uses the same pinned image and selects
compatible workers that already reported it cached. It allows queue time
and limits the worker command to 80 minutes after launch. It stages
NexuML `96e82615` and NexuLibrary `a3a23f0`, including the continuous
playback fix, and scores separately exported policies from the resumed
checkpoints.

The cached-image Job ran on `cip-gpu-2` (RTX 4000 Ada, driver 580.126.20).
It installed uv-managed Python 3.12.15, synced the unchanged Physical AI
lock from clean sources, installed NexuLibrary and launched native Isaac.
Before the first PPO update, Isaac Lab tried to take the ground-plane
asset download lock in `TMPDIR` on SeaweedFS and stopped with
`OSError: [Errno 5] Input/output error`. The full `job.log` is retained in
that Job's persistent run directory. `nexuml-ika-readiness-1220013015`
repeats the same recipes and revisions with worker-local temporary
files and asset cache, and explicit persistent directories for
recordings, checkpoints, exports and MLflow.

The local-scratch Job reached `cip-gpu-5` and completed joint PPO:
1,024 → 2,048 frames, 80 → 160 optimizer steps, and a standalone export
from the resumed checkpoint (`9a0dd8b6…`, package `3d766c28…`). That export
played three complete paced episodes at seed 91. Separate Arena scores
each returned 0/3 on starts 166–168, with identical outcomes, native
reach records and 120-tick episode lengths. Viser released port 8081
after playback and after watched scoring. Recovered both MLflow reports,
source identities and all six native records after the worker stopped:
`f07de997cfab49ecb7688b0efb05053a` (headless) and
`86a87e45c33f44bc8984775f802453e6` (watched). `job.log` and the run's
`joint-ppo/reports/` are retained on the PVC.

The same Job recorded both ACT HDF5 inputs (`62e9dc04…` train and
`c19b6cac9…` test) but Lance failed to rename a table metadata file during
finalization on SeaweedFS. No ACT fit ran. `nexuml-ika-act-1220022138`
uses those exact retained inputs and finalizes Lance on worker-local storage
before fitting. It retains a checked copy of the finalized dataset and
persists the fit and score outputs on the PVC.

The ACT Job completed on `cip-gpu-2` under the same lock. The fresh
conversion retained three train and two test episodes (275 frames).
The archived `lerobot_lance.tar.gz` (`4e940f2d…`) reopened offline in
the maintained reader, and both camera views and 8×6 action windows
decoded at the first and last frame. ACT fitted and resumed 8 → 16
optimizer steps (MLflow `b0c0ff667b114808a64828a02ffd821a` →
`611d6f550e03458d8bfbc0633a75a7da`). The standalone checkpoint export
(`b7c48cc0…`, package `042af43b…`) played three complete paced Viser
episodes at seed 91; the listener closed after playback and scoring.

The separate headless (`c84c451f35954136918d3e9534408494`) and watched
(`3a0e000b2e554fedaf69969f07c8f194`) Arena scores both returned 0/3
on starts 166–168. Package digest, initial poses, 120-tick lengths and
the absence of completed manipulation milestones matched. Failure
traces were not identical: the largest per-tick distance difference was
0.033 mm and the largest distractor displacement difference was 0.295 mm.
Both MLflow reports and six native files were recovered after the Job
exited. See `job.log`, `lerobot_lance.tar.gz` and `lift-act/reports/`
in the ACT Job's persistent run directory.

Both worker-side lifecycles are verified on ika. The private laptop and
unaided second-operator observations in [§15](tasks.md#15-operator-readiness)
remain open.

## Historical baseline

Snapshot: NexuML `36ed0b7a`, NexuLibrary `1ea53ec`, NexuMLTutorial
`dc49539`. This supersedes the
status table in [baseline](baseline.md), not its original observations.
The [migration audit](migration-audit.md) identifies the pre-move trees,
original commands, patch order, package revisions, licenses and regression
selections. Results below retain their run revisions in the linked reports;
the snapshot is not a claim that every job was rerun on these heads.

## Follow-up verification on 2026-12-17

The checklist at that verification was **86/114**. The D9 protocol and `uv.lock`
(SHA-256 `e6802d920da1f99e07b836acc9952ec796f70abdc78e13ea796e95a86e2c3fc2`)
are unchanged. These results supplement the existing archive.

- NexuML [dc50641a](https://github.com/NexuFed/NexuML/actions/runs/50009692745)
  passed hosted Python 3.12–3.14. Kubernetes job and resource checks
  passed on both the minimum and locked clients, including serialization
  of the reviewed Job, RayJob and PyTorchJob dry runs. Hosted type errors
  fell from 32 to zero. The static job still failed on 16 warnings.
  The follow-up removes redundant casts and updates renamed diagnostic
  names without changing the CI policy. The Isaac job ended during
  installation, before the GPU check. GitHub returned no job log.
- NexuLibrary [4accecf2](https://github.com/NexuFed/NexuLibrary/commit/4accecf24cffa02950304ee39c8e387d9b13cc17)
  passed 297 robotics tests with 23 skips on CPU with LeRobot. Four
  skipped cases passed separately after staging the simulator and
  controller dependencies. Virtual analog trigger and bimanual inputs
  passed. The native Newton G1 test reproduced frame 1 on automatic
  reset with the previous implementation, then passed both original
  and full-clip modes with the [reset fix](https://github.com/NexuFed/NexuLibrary/commit/b39ed5bee52e4282ac7890afc8612d7ff3d20933).
  These are CPU checks with selected dependencies. The unified worker,
  live human intervention and learned tracking gates remain open.
- A native Newton CPU development comparison on the same eight
  clear long starts settled 0/8 with the original closed jaw and
  4/8 with [transverse yaw](https://github.com/NexuFed/NexuLibrary/blob/f7c03721b0de1207c59b1a4954c4c66cf0ec8d93/reports/robotics/so101/push-development-diagnostic.md#transverse-jaw-development-probe).
  Both ran without cameras, directly through Isaac Lab. These are
  repeated diagnostic starts. Keep the original collection settings,
  ACT package and validation screen unchanged pending qualification.
- [Paired LeWAM RGB errors](lewam-results.md#paired-rgb-error-on-the-eight-lift-starts)
  favor copying at every measured camera and horizon. All four
  shuffled-action intervals cross zero.
- NexuMLTutorial [c81ed95a](https://github.com/NexuFed/NexuMLTutorial/commit/c81ed95adce1994f84939d76fc79876a3222fc6e)
  covers SAC and TD3 continuation, Arena report identity and virtual
  versus live G1 controller recording. The local tutorial suite passed
  29 tests with CUDA and ONNX skipped.

## Robotics handoff verification

Review baselines: NexuML `b5f751a6` versus CI base `9e084086`,
NexuLibrary `836fce1`, NexuMLTutorial `14bdb93`. The local
implementation is NexuML `92263c6f` and NexuLibrary `8578529` plus
the mixed-push correction `1e505ae` and live-control proof `e828641`.
D9 stays in force.

**Software.** The same Python 3.12 interpreter, dependency search path
and CPU-only `pytest --cov=nexuml --cov=nexuml_library --tb=short`
suite produced 3,760 passed, 166 skipped and seven failed on base;
3,807 passed, 166 skipped and two failed on the branch. Both remaining
failures are in `test_torch_adapter.py`: registry identity and a
fresh-process Torch import. Without the Classic fallback path, the
fresh-process check passes on both revisions; the registry check still
fails on both. The five inherited Ray-placement/media failures are fixed
in the branch suite. The production TorchRL collector shutdown check
remains enforced; the placement test exercises the path after admission.
The media diagnostics name installable dependencies directly.

Static checking on the same Python and Classic search path dropped from
151 errors and 17 warnings at the original branch anchor to 34 errors
and 17 warnings. The final diagnostic messages match the base multiset
exactly after removing line/column numbers. Focused final NexuML tests:
409 passed, 37 skipped, 64 subtests passed. NexuLibrary task and training
tests: 143 passed, 16 skipped. Its full lint still reports the existing
`F402` in `src/nexulibrary/layers/model/vit.py`; changed files pass its
CI lint selection. NexuML lint, format, lock, docs, and strict OpenSpec
validation pass.

Pendulum TD3 and SAC now enter the normal acceptance inventory. Both ran
to a real SIGTERM at 64 frames, resumed to 1,024 frames (186 and 372
optimizer steps), exported actors with matching trainer weights, and
scored two independent 200-tick evaluation episodes. Exhausted resumes
did not alter the checkpoints. This checks execution and restore,
not policy quality.

**Local native runtime.** Both directions of each G1 and SO-101 mapping
mismatch fail during exported `evaluate` and `play` admission. Matching
exports completed native steps; the five-case admission suite also rejects
a live arm-scale discrepancy under nominal metadata. Capture, mixed-lane
resets and first-tick contacts, Arena setup/rollout/close and brightness admission, historical
action-setting comparisons, and the region/tray, single-order SmolVLA,
sequence and G1 diagnostics are in
[NexuLibrary's native checks](../../../../../NexuLibrary/reports/robotics/implementation-handoff-checks.md).
Those checks use the shared Isaac Lab 3.0 lock. The hosted Isaac CI failure
was an Ubuntu package-download failure before simulator execution. The
workflow now obtains headers from writable uv-managed Python; the hosted
Isaac and Python 3.13 jobs have not been rerun. The lock still has
11 installed metadata mismatches, and the WAM Git revisions are pending
publication. The live Ray head reports 2.57.0 versus locked 2.58.1, a Ray Train
blocker. A later Ray Jobs attempt hit a separate worker startup failure
documented below. There is still no local human input device for
simulated teleoperation.

**Learned push (12.4 remains open).** The frozen 24/4 actor's historical
seed-17 score remains 27/50. On matched clear long starts the fixed teacher
made contact but failed to deliver red into the goal radius. A fresh
16-start follow-up settled 1/16 each with fixed and speed-capped sweeps,
with one gain and one loss. See the
[NexuLibrary push diagnostic](../../../../../NexuLibrary/reports/robotics/so101/push-development-diagnostic.md)
for the collection audit, failures, contact traces and paired results.
Improve the teacher's delivery before a matched-budget fit. The 35/50
screen and later scoring prerequisites stay unchanged. No learned-quality
or runtime gate closed in this handoff.

## Native Arena scoring and tracking

The [NexuLibrary verification record](../../../../../NexuLibrary/reports/robotics/implementation-handoff-checks.md#independent-arena-and-tracking-verification)
identifies official Arena and generic Isaac entry points, shared
cross-model conditions, native episode and media artifacts recovered
from MLflow and TensorBoard, checkpoint/export lineage, and the timing
breakdown. The [SO-101 joint-reach tutorial](https://github.com/NexuFed/NexuMLTutorial/blob/e53791e/tutorials/13_so101_arena_policy.md)
shows the shared runtime, training, saved-package scoring and playback.
The installed Arena runner keeps named runs serial and the
ten-layout paired shards remain the measured option. These checks cover
software and local runtime behavior. The two-start push media run,
continuous-gripper admission, G1 hold control and four-tick reference
tracking run add no learned qualification. D9 and all historical scores
remain in force.

## Qualification follow-up

- **Software:** the identical Python 3.13 CPU environment reproduced the
  five base Ray/media failures and all 125 branch failures before the
  follow-up fix. The branch failures came from stale CPU mocks for the
  moved action check (118), checkpoint tests without a logger (six),
  and the generated container-lock fingerprint (one). The repaired
  fixture, checkpoint, and packaging tests passed 274 checks. The
  final branch passed 3,698 tests, 605 subtests, and 70.85% coverage
  (234 skipped); base `9e084086` passed 3,653 tests and 605 subtests
  with 70.27% coverage (232 skipped, five failures). The container
  generator changed only its fingerprint. Shared-interpreter
  `ty` 1.3.0 results are identical at 56 errors and 17 warnings on base
  and the patched branch. A separate local run passed 24 selected
  native-transition and Arena checks. The hosted Isaac job completed
  successfully on `036284ac`. The trusted scenario-file callback fix
  also passed 276 focused tests and a native PPO checkpoint/resume.
  The earlier run's Python matrix was cancelled by a subsequent push.
  On [the follow-up run for `91ba70b1`](https://github.com/NexuFed/NexuML/actions/runs/49938439594),
  native Isaac and Python 3.12, 3.13 and 3.14 passed. Hosted Python
  3.13 reported 3,661 passed and 271 skipped. Static still reported
  32 errors and 17 warnings, versus 33 and 17 on base. Comparing file,
  severity, code and exact message found no branch additions. That
  static failure still failed the aggregate CI check.
- **Runtime:** a [NexuCluster job](https://github.com/NexuFed/NexuLibrary/blob/fb7a20eb6edc3e28bb452a1448049943324e3675/reports/robotics/implementation-handoff-checks.md#nexucluster-locked-runtime)
  installed the unchanged `physical-ai` lock into one environment and
  scored two G1 locomotion packages concurrently, one per allocated GPU.
  The cached NVIDIA base and verified `imgui` build reached native
  execution despite the private Harbor pull timeout. This is Kubernetes
  runtime evidence; the Ray worker and WAM installation gates remain open.
- **Push:** [fresh paired development trials](../../../../../NexuLibrary/reports/robotics/so101/push-development-diagnostic.md#delivery-follow-up)
  favored the open jaw by 4/16 to 1/16, with a paired interval spanning
  zero and more distractor contacts. Keep the existing default and the
  35/50 screen; no new fit or reserved run.
- **Region/tray:** a [ten-tick arm hold at opening](../../../../../NexuLibrary/reports/robotics/so101/curriculum-controls.md#arm-hold-at-learned-opening)
  changed region 5/8→5/8 and tray 4/8→3/8 on paired development resets.
  The only tray loss had diverged before opening, so it cannot be
  attributed to the hold. There is no evidence for changing retraction.
- **SmolVLA:** on [single-order development resets](../../../../../NexuLibrary/reports/robotics/so101/curriculum-controls.md#smolvla-closure-gating-diagnostic),
  a simulator-only closure gate gave the same 1/8 lift outcome. Preventing
  five premature closures did not bring the tool into the approach
  radius on any of those starts. The [offline camera comparison](https://github.com/NexuFed/NexuLibrary/blob/fb7a20eb6edc3e28bb452a1448049943324e3675/reports/robotics/so101/curriculum-controls.md#smolvla-camera-pairing-and-jaw-timing)
  found that both correctly paired views improved early arm commands,
  while the matched model still mistimed nine of 64 commands around
  closure. Learned lift and paired language remain open.
- **Diffusion:** the [denoising-step control and checkpoint replay](https://github.com/NexuFed/NexuLibrary/blob/fb7a20eb6edc3e28bb452a1448049943324e3675/reports/robotics/so101/curriculum-controls.md#ddim-denoising-step-control)
  kept all 467 recorded-validation jaw decisions unchanged and increased
  arm command error when moving from 10 to 20 steps. The exact
  69,111-update checkpoint restored bit-exact CPU actions, and its
  re-export matched the prior development score and outcomes (1/8)
  via native Arena. The frozen 12/50 validation result remains unchanged.
- **G1:** [the recovered teacher and student](../../../../../NexuLibrary/reports/robotics/unitree_g1/ppo-scale.md#frozen-teacher-and-student-on-matched-development-seeds)
  both scored 0/8 on matched development seeds with four changing
  commands. The student completed one full episode and missed both
  velocity limits. The stronger zero-entropy export also showed
  [weak response on isolated forward and yaw pairs](../../../../../NexuLibrary/reports/robotics/unitree_g1/ppo-scale.md#isolated-forward-and-yaw-response).
  A [matched forward-only training screen](../../../../../NexuLibrary/reports/robotics/unitree_g1/ppo-scale.md#forward-only-curriculum-on-matched-starts)
  did not improve forward command response on eight fresh development
  starts, so it did not advance to changing commands or distillation.
  The [matched-budget RSL-RL reference](https://github.com/NexuFed/NexuLibrary/blob/fb7a20eb6edc3e28bb452a1448049943324e3675/reports/robotics/unitree_g1/ppo-scale.md#native-rsl-rl-walking-reference)
  also missed the survival screen (1/8 at each forward command).
  The separate [full-clip tracking diagnosis](../../../../../NexuLibrary/reports/robotics/unitree_g1/motion-tracking.md#full-clip-wrist-and-anchor-diagnosis)
  attributes the first wrist failures to both low torso height and
  additional wrist error relative to the torso. Removing reset jitter
  did not eliminate failure in the single diagnostic control.
- **G1 manipulation:** two [additional IK-Abs parents](https://github.com/NexuFed/NexuLibrary/blob/fb7a20eb6edc3e28bb452a1448049943324e3675/reports/robotics/unitree_g1/autodata.md#additional-ik-abs-parents)
  produced four successful and four failed scripted episodes. The
  base moved 104–141 mm despite zero planar commands. The expanded
  518-update ACT fit reduced mean right wrist error from 120 to 109 mm
  on matched offline frames; its raw left quaternion norm error grew.
  Stationary-base behavior and Pink/AGILE Apple-to-Plate remain open.
- **Lift teacher:** the original [privileged PPO teacher results](../../../../../NexuLibrary/reports/robotics/so101/curriculum-controls.md#reserved-state-teacher-qualification)
  meet the SO-101 teacher floors for all three seeds. The current-lock
  confirmation rerun `raysubmit_yC8FZGqvsMxNwbGG` did not enter the
  simulator. The allocated worker's `wait-gcs-ready` init container
  could not mount `/run/nvidia-persistenced/socket`; the stop request
  for this submission was accepted. The head still reports Ray 2.57.0
  against locked 2.58.1. A separate read-only `ray-data` mount recovered
  the exact historical exports and trainer checkpoints. The original
  packages predate semantic action admission. The [verified re-export](../../../../../NexuLibrary/reports/robotics/so101/curriculum-controls.md#re-export-for-current-native-action-admission)
  keeps the original tensors and adds the verified native mapping.
  The local current-lock rerun matched all 300 historical benchmark and
  confirmation outcomes and reached 46/50, 50/50 and 49/50 on the
  lateral suite. One lateral result and three paired control results
  changed, including a 44/50 seed-73 control. All 600 outcomes and
  their provenance are retained. Current-worker proof and the linked
  G1 tasks remain open.
- **WAM:** the [LeWAM branch artifacts](lewam-results.md#calibration-and-rgb-retention-for-future-object-scoring)
  now include calibration and optionally save each aligned RGB prediction
  for independent object scoring. The frozen RGB cube readout passed
  its recorded-frame floor on 50 independent parents. On one development
  parent, LeWAM lost to copy-last for both RGB and readout displacement.
  Forecast quality remains open. The patched LeWAM wheel passed 46
  upstream tests and the combined patched-wheel placement/forecast check passed 69 with three
  skips on the shared interpreter. A candidate resolution with both
  local wheels added only `lerobot-policy-wam` and `cosmo-small-wam`;
  existing package versions were unchanged. Git publication,
  installed-worker proof and model quality are separate open gates.
- **Sequence:** the [Arena handoff follow-up](../../../../../NexuLibrary/reports/robotics/so101/curriculum-controls.md#paired-arena-comparison-of-scripted-handoff-timing)
  completed the same 10/12 nominal and 2/2 recovery development layouts
  for fixed and settled timing. Settled timing shortened successful
  runs. The earlier paired loss remains, and learned sequence quality
  remains open.
- **Corrective learning:** two [automated correction rounds](../../../../../NexuLibrary/reports/robotics/so101/curriculum-controls.md#act-correction-round-one--aggregated-student)
  across seeds 17/42/73 already demonstrate student-visited suffixes,
  repeated aggregation and matched-budget evaluation. Fresh results
  were 142/150 corrected versus 136/150 IK-only on 50 shared layouts.
  Task 11.1 still needs simulated human interventions; local input devices
  and OpenXR runtime are unavailable.

Receipts and checksums are in `qualification-follow-up` under the
[NexuLibrary handoff evidence directory](../../../../../NexuLibrary/reports/robotics/implementation-handoff-checks.md).

## Reproduce the environment

Linux x86-64, Python 3.12, local RTX 4080 SUPER (16 GiB).
Candidate `uv.lock` SHA-256 `2d6921c280d26cf7908031cb3d155370d0df42226cd736e0b3115caab949fe9f`
adds official AutoData `d2ac720d` and pyzmq 27.3.0. Lock check and
Physical AI sync passed. After reinstalling the sibling wheel, isolated
Python resolved NexuLibrary and AutoData core/interfaces inside `.venv`;
AutoData's installed Git commit matched the lock. TorchRL, LeRobot, LanceDB,
ACT, Diffusion and SmolVLA imported without loading Isaac Lab, Isaac Sim
or Kit, then AutoData, Isaac Lab and Arena imported in the same process.
The original generation probe used AutoData from source on the preceding
lock `ce715c6d60480bf7d562673ad7e18da3ae027666fc7820c9704f128868b27ddf`.
The previous `461c8f59…` lock selected the same packages. Only the
`robot-data` lower bound changed: LeRobot 0.7.1 provides
`encoder_drop_on_full=False` for lossless queue handling during offline
export. One dropped RGB frame in a 216-episode export shifted subsequent
video timestamps by 50 ms. Both outputs were rebuilt from HDF5; all
12,698 windows and per-camera durations passed. The LeRobot, HDF5 and
MCAP test selection passed 87 tests including simulated backpressure.
From NexuML with the sibling checkout at the stated revision:

```bash
export UV_PROJECT_ENVIRONMENT="$PWD/.venv"
uv lock --check
python scripts/sync_physical_ai.py "$UV_PROJECT_ENVIRONMENT" --dev
P="$UV_PROJECT_ENVIRONMENT/bin/python"
uv pip install --python "$P" --no-deps ../NexuLibrary
uv pip check --python "$P"
```

On `2d6921c2…`, `pip check` is **not clean**: 12 findings across 414 installed packages.
In addition to the prior 11, the sibling installed with `--no-deps`
requires `timm>=1.0`, locked for classic but absent in this profile.
Lock `13417fe7bcbb59b4e92db72b3424ca14eec9d2b46d2b505e42d4e363b1975b3c`
adds the existing timm 1.0.32 resolution to `physical-ai`. No package
versions changed. Lock check and local `--dev` sync passed. Reinstalled
NexuLibrary without dependencies. `uv pip check` now reports 11 findings
across 415 packages; timm is resolved. In one isolated process, imported
timm, NexuLibrary, LeRobot, TorchRL, LanceDB, ACT, Diffusion and SmolVLA
without loading Isaac Lab, Isaac Sim or Kit, then imported AutoData,
Isaac Lab and Arena. Installed curriculum tests: 33 passed, eight skipped.
Regenerating the CUDA 12.8
container lock changed only the input fingerprint. Packaging checks: 37 passed.
Review the root `override-dependencies` on upgrades: Sim core/filelock,
Lab/Transformers, kernel/Click and WebSockets, robot/CPU ONNX Runtime,
LeRobot/single OpenCV provider, TorchCodec/NPP, Hydra, packaging, urllib3
and requests. No global NumPy override. Remove a workaround only after
checking upstream metadata, regenerating the lock, syncing a fresh target
and repeating native transitions, video decode, learner update/resume,
package replay, independent scoring and worker tests. Do not edit the lock
by hand. The two WAM sources are **not installed by this lock**. The
[patch handoff](migration-audit.md#local-patch-handoff-unpublished) is for
local verification only. User-published reviewed Git revisions and an
installed Ray worker run remain necessary. No second runtime qualified.

### Stock worker: unified CartPole submission

Job `raysubmit_GhpDvHmW9h2W9F6c` requested one CPU, one GPU and
`pool_gpu_workers:0.01` with the candidate lock above. Staged six local
CartPole episodes and the ordinary LeRobot reader. The dashboard log
WebSocket disconnected (1006); the HTTP job record and logs subsequently
confirmed failure **before training**. During `git submodule update
--recursive --init`, AutoData → Arena → Isaac-GR00T and IsaacLab used
SSH and failed host-key verification despite the command-scope HTTPS
rewrite. The sync helper now supplies a temporary Git config for the
whole subprocess tree. Local packaging tests verify URL expansion,
inherited settings and cleanup. This is a Ray Jobs entrypoint with local
execution inside the job; distributed Ray Train also needs a compatible
cluster version (dashboard 2.57.0 versus locked 2.58.1).

Retry `raysubmit_s8zkbYqeiqYkSpE6` **succeeded** with the same resources
and `2d6921c2…` lock. Stock worker Python 3.12.13, uv 0.12.1, Git 2.34.1.
The per-run sync prepared 410 packages in 31m42s, including the locked
Arena and AutoData Git revisions, Isaac Lab 3.0.0, Sim 6.2.0.0, LeRobot
0.7.1, LanceDB 0.42.1 and Torch 2.11.0+cu130. Ordinary LeRobot offline fit
on `cuda:0` completed 16 optimizer steps; test action MSE 1.065914. The
worker reported the step-16 checkpoint and inference package. No simulator
startup appeared in logs; that alone does not establish import isolation.

The separate end-to-end harness `raysubmit_Cy3sL82HtzhvpM5e` used
`13417fe7…` but omitted the SDK profile's worker-local cache variables.
Extraction of `py-spy` failed with errno 5 flushing `/mnt/data/uv-cache`
on the JuiceFS claim before training. Use the existing profile settings
(`UV_CACHE_DIR=/tmp/ray/uv-cache`, hardlinks, four downloads, 600 s
HTTP timeout) for the install, reserving `/mnt/data` for durable outputs.

With those settings, `raysubmit_gp2UR3K5aEjFUwpX` prepared 411 packages
in 16m39s and installed them in 698 ms on worker-local ext4. Confirmed
`13417fe7…`, timm 1.0.32 and Torch 2.11.0+cu130. A fresh `nexuml evaluate`
on `cuda:0` read the earlier job's step-16 package from the shared claim.
Both episodes truncated natively at four steps. Mean return 0.05427443
matched the [local step-16 check](viewing-results.md#public-cartpole-tutorial)
to the reported precision. This verifies cross-job reload, not balance.
The job then **failed**: evaluation had already created the new log
directory, so the harness's `mkdir` of its parent stopped collection.

```text
Earlier worker artifacts, SHA-256
step 16 ckpt 7b031e461248f8290f586d34371fb3e0b91dc0a5b809ab890b74c73932321878
step 16 pkg  2ef1a170c05a57d8b64e3203a16bd756f64baaa2e5caa499dd4a1486c2cd4b1d
```

### Stock worker: collection through resumed playback

With `13417fe7…`, `raysubmit_8qVHXzE1npkLe6Ar` completed capture,
dual export, ordinary LeRobot fit/resume, both evaluations and headless
playback. Viser playback failed on occupied port 8080. Tutorial `0ca48c1`
uses the released evaluation port 18371. `raysubmit_CUPs5ZL1GzT3MFFZ`
verified all five earlier artifact hashes, then repeated the cycle in
`/mnt/data/nexuml-runs/episodic-cycle-6e5841864e82`:

- Both CUDA fits left `isaaclab`, `isaacsim` and `omni.kit.app` unloaded.
  Four optimizer entries advanced 16→24 with finite second moments, all
  four weights changed, test action MSE 1.065914→1.023915.
- Step-24 headless and watched evaluation returned 0.05439246 each
  (two episodes). Headless and Viser play each reached 32 transitions,
  eight episodes, seed 11000. Both servers stopped and a fresh bind passed.
- The job **failed after playback** on the additional Lance comparison:
  TorchCodec could not find shared FFmpeg libraries on the stock image.

```text
native HDF5  a95f415aa409c7c3f06257d9be2d49f6c87747af38e8f8ead0345a9f9aac1b57
step 16 ckpt db94301c5f9d5f0801a76fff5f80cc298a77071a044a4c7d42abf9a6ae3327c1
step 16 pkg  0ab7cef3987af4add6ca50de32401e2356f51c3388e53f4c8ab3a861372e2a6f
step 24 ckpt 483c88f27c01175af4f9ccc2118c4a4523a3b645961c5a05cface41a30b1fd91
step 24 pkg  a555b20dab71e7178a0ddac84bba1f8dc3a9ec736b0ebf118b08423a1ea99ee3
```

`raysubmit_xAbic5AczcDxhbLs` verified that lock and all five artifacts
above, then read the same export in a new job. Job-local FFmpeg major
names exposed the locked PyAV libraries to TorchCodec without changing
the image via the [historical launcher](https://github.com/NexuFed/NexuML/blob/3c2ef1dc/scripts/physical_ai_video.sh).
Process maps confirmed
`av.libs/libavutil-…so.59.39.100` and `libtorchcodec_core7.so`. Both
readers returned identical inputs, targets and two-step padding for 64
training and 32 test windows, without importing Isaac Lab.

Separate public CLI submissions exercised `ray-jobs-sdk` with one CPU,
one GPU and `pool_gpu_workers: 0.01`. `raysubmit_bwnSugyDaSYAi3dM`
linked the earlier LeRobot export into a fresh output root and trained
16 steps on `cuda:0` (test action MSE 1.065913677). It wrote a checkpoint
and package under `/mnt/data/nexuml-runs/episodic-sdk-fit-LsnQoDTT`.
`raysubmit_tH3kDZ1nMguVfen6` verified the lock and earlier step-24 package
hashes above, then played that package with the explicit tutorial scenario
at seed 11000: 32 transitions, eight episodes, Viser stopped on loopback
18371. These jobs used a local learner inside the worker, not Ray Train.

Separate Kit PhysX recording `raysubmit_He3MQvj6HVsmrknL` failed:
`vkCreateInstance` failed twice, GPU Foundation could not create a device
and the RGB reader rejected an all-black frame. With the existing private
native setup, `raysubmit_XVRMKMx1AGMiJXMf` passed [bounded worker
recording](viewing-results.md#bounded-joint-reach-media) under `13417fe7…`.

Stock worker `raysubmit_DnTc2Xgji7DkNQYd` also trained separated-lift
PPO with `--watch 18372` on `cuda:0` (4,096 frames, 64 optimizer steps).
Viser stopped. Independent Arena startup failed because the submission
did not propagate the Kit license setting. Checkpoint SHA-256
`efd1f182c69bb657dc3e5dd7153367650746d0711025463f034d6e8ff2bb493d`.

### Completed local and Ray Jobs command checks (6.3, 10.6)

Repeated the integrated cycle locally using the synced `.venv`, identical
lock and tutorial scripts. The six-episode native HDF5 matched the worker
byte-for-byte (`a95f415a…`). Both local CUDA fits imported none of
`isaaclab`, `isaacsim`, `omni.kit.app`. Four optimizer slots and four
weights advanced 16→24. MSE, both evaluation returns, playback lengths,
port reuse and all 96 reader comparisons matched the worker results below.
Local step 24 SHA-256:

```text
ckpt 61bad5627589acb6ea14bc10a360b9aa62be75d0e159cfd7b7fe5e841aa666cf
pkg  7decd849bd2fa23a60aa4b7b16ebd946084e0a2950df05c777c31a3d3da72376
```

The native runtime keeps actions and observations on the simulation
device. `_isaaclab_viser.py` uses the simulation device and selected
lanes without adding a host copy of the training batch. CPU-only RGB,
Viser, runtime, definition, training spectator and playback regression:
285 passed, 21 skipped. See [browser isolation](viewing-results.md#live-runs)
and [bounded recording](viewing-results.md#bounded-joint-reach-media)
for live checks. This qualifies the execution paths, not connected
Ray Train or installation of the two unpublished WAM packages (0.6).

`raysubmit_X8RzuWNMU9Y7xKz3` completed the entire public cycle in
`/mnt/data/nexuml-runs/episodic-cycle-c112da429213` using `13417fe7…`
and that historical launcher. The native HDF5 digest matched the
previous cycle. Both CUDA fits left simulator imports empty. All four
optimizer slots and weights advanced 16→24; MSE 1.065914→1.023915.
Headless and watched evaluation each returned 0.05439246. Both playback
modes reached 32 transitions/eight episodes; port 18371 rebound. Both
readers matched all 64 training and 32 test windows in this same job.

```text
step 16 ckpt 6f8d315daf7a47568076ed9bc88e4b382680f2afe080988a717f0b6122659b37
step 16 pkg  46b7532dc363af0f950aa2b99bfb1e12de496046c2acef73b83126938cdb4c0d
step 24 ckpt 7bd1444f269196c6ce9a74e5ef94a567c9152a0e850d0aa2e025db3acba2d77a
step 24 pkg  1918bed263371cf29203c9f3c4bc90555a3934ba99d92c36f05dc585a28b3a94
```

`raysubmit_GNHQwmAPgX5aCpf7` propagated the existing Kit license
setting, verified the watched PPO checkpoint above and ran independent
`evaluate --trainer-checkpoint` twice on `cuda:0`. The development
scenario used `stage_evaluation(state_task(), 'so101-pick-lift-spaced-v2-development',
suites={'benchmark': range(166, 168)})`. Headless and `--watch 18372`
both scored 0/2 at frame 4096, 120 ticks per start. Throughput was
11.60 and 96.52 ticks/s respectively; sequential runs do not isolate
viewer overhead. Separate Viser checkpoint play stopped at 32 steps,
seed 166. See [local checks](viewing-results.md), tutorial `34cd7fb`
and NexuLibrary `3f96140`. This covers CLI execution, not distributed
Ray Train, installed WAMs or policy quality.

Independent conditions used the same `f7b97467…` PPO package in two
Ray Jobs on different GPU workers. Their evaluation intervals did not
overlap. Verified both returned report digests, state and adapter hashes,
and reconstructed milestones from both complete 120-tick failures.
Seed 9000 reached approach and grasp proxy at 0.30 s; 9001 reached
neither. Both failed locally too, but tick traces were not bit-identical.
Raw reports remain under `/mnt/data/nexuml-runs/`:

```text
raysubmit_JYspWsw1SSCvFLS7 episodic-condition-9000-469dee852911/report.json ca75e7e7c08eff38299cc23c16e2cb25493835f9327f576f59e4aada27d60d44
raysubmit_mUCLhU1rYFpFgeTm episodic-condition-9001-30123284b3aa/report.json 7950486620125f057d185c8f13148da98a955f421a409d24955160159f400f59
```

Two larger shards reloaded the same seed-17 jaw-balanced PPO package
`d179f365…` under `13417fe7…`. Verified identical actor and adapter
digests, ordered disjoint coverage, both report hashes and milestones
from all 1,680 failure ticks. Validation 9000–9024 scored 15/25 and
9025–9049 scored 21/25. Compared with the original 37/50, only 9039
changed success (to failure); 9033 and 9039 changed length. These are
replays, not additional trials. Both ran on worker `46lnv` with a
29.598 s gap between scoring intervals, so no concurrent speedup claim.

```text
raysubmit_Z65SGVTAcUTdZLnP episodic-shard-9000-29e8ba220e6a/report.json 5e5842d303ccd0ed43e9958cc519d8f4f5eb7851b09f545c4d04acce18e01ac0
raysubmit_h6fn2Pa4Jt1Z2njq episodic-shard-9025-7dc58140ad23/report.json 92c92aa2a975eeb2fbec1fe119aa81cb5102dd5b8b886bdde1a88386dab85681
```

## Commands and checks

Use an absolute `RUN` on writable storage. In the matrices, **T** and **E**
use the listed training and evaluation files under `$R`; **P** uses the
playable evaluation file. Set model, data, asset and execution variables
as in NexuLibrary `configs/robotics/README.md`. **B** is the installed
private suite; **D** exercises public policy/data behavior.

```bash
L=../NexuLibrary
R=$L/configs/robotics
C=$R/so101/cube_stack
# T / E / P
"$P" -I -m nexuml train --scenario-file "$R/$TRAIN"
"$P" -I -m nexuml evaluate "$POLICY" --scenario-file "$R/$EVAL" --device cuda:0
"$P" -I -m nexuml play "$POLICY" --scenario-file "$R/$EVAL" --device cuda:0 --steps 32 --seed 166
# C: scripted capture and dual export; use separate, disjoint test starts
"$P" -I "$C/collect.py" "$RUN/train" --commands "$L/tests/robotics/fixtures/seed162.npy" --seed 162
"$P" -I "$C/collect.py" "$RUN/test" --scripted --seed 166
"$P" -I -m nexulibrary.robotics.data.export "$RUN/data" --train "$RUN/train/dataset.hdf5" --test "$RUN/test/dataset.hdf5"
# B / D
HF_HUB_OFFLINE=1 NEXUML_RUN_SIMULATOR_TESTS=1 "$P" -I -m pytest -q "$L/tests/robotics"
"$P" -I -m pytest -q tests/core/test_{arena_policy,lerobot_data,hdf5_episodes,policy_playback,independent_policy_evaluation}.py
```

The 162 command uses the retained fixture identified in the migration
audit. Do not assume a rerun is byte-identical. Verify native success before
selecting imitation data. Six-action Newton, 20 Hz, front/wrist 96² RGB.
Forward train/test are the ACT, Diffusion, single-order SmolVLA and WAM
pair. The paired SmolVLA smoke adds reverse 162/165 train and 166 test.
HDF5 SHA-256:

```text
forward 162 e9b6ed6eda32b8594c00eea419929032d283f41f0fb42a92aea21dcec907581e
forward 166 eb1f0d63e4886144913936ae3a0d4ac2cadefda19f8c05b414e70a2413ab6e30
reverse 162 03147c6320d3c1aa4863d3f4ab9bb2d90bcfc2eb1b8631b9c2f1d35d908446c6
reverse 165 deed4feedf6922daf46ecdd3fd43525d9352b1869924c2d772d0222d2e2abfe0
reverse 166 7d9e0555abb207fa5a82c4d072a4ea74a74dccd3ba79c954d43f12baeff2f7ee
```

## Storage rerun

`NEXUML_STORAGE_BENCH_ROOT="$RUN/storage" HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 "$P" -I scripts/benchmark_episode_storage.py`
with a fresh directory, LeRobot 0.7.1, seed 42. CPU only, one run, same
synthetic design as the historical benchmark; rates are zero / one worker.
These are not training speeds or a matched GPU comparison.

| Backend | Bytes | Write seconds | Samples/s | Windows/s |
|---|---:|---:|---:|---:|
| NumPy mmap | 5890709 | 0.048 | 30266 / 67129 | — |
| Lance | 6363389 | 0.559 | 951 / 1270 | — |
| LeRobot | 1463106 | 1.529 | 459 / 557 | 318 / 321 |
| LeRobot Lance | 1485584 | 1.058 | 902 / 1278 | 619 / 812 |

## Scenario inventory and outcomes

Compared with [the exact catalogue](robotics-layout.md). Names below omit
`.py`. “Migrated” describes preserved functionality, not a competent
controller. A missing file has no runnable command or passing test. B checks
include `test_so101_curriculum`, `test_so101_placement`, `test_so101_arena`,
`test_g1_locomotion`, `test_forecast` and `test_ppo_bounded`.

At this snapshot 45 of 58 target Python paths exist literally. The other
13 comprise one differently named Diffusion scenario and 12 missing
entries. Eighteen additional paths cover joint SAC, separated lift, physical
tray, paired export, continuous sequencing and offline G1 ACT (64 files total including
NexuLibrary `5aae8cd`). D passed 153 tests
offline. The five recording digests above were checked against the files.

| SO-101 directory and files | Command / evidence | Status |
|---|---|---|
| `pick_lift_spaced/distillation` | T, `NEXUML_SO101_TEACHER`; E/P uses `vision` | Qualified seed-17 state teacher frozen (eight tensors identical); all eight student tensors changed after 262,144 frames, 32 lanes. Joints, velocities and front RGB only. [Teacher-free playback](viewing-results.md#separated-lift-package-playback) passed. At 64 updates: three approaches and grasp proxies, no lifts, 0/50. At 2,048 updates: 16/16/1 sustained out of 50 (17/42/73), mean 22%, below 40/50 each. Verified 6,000 and 14,040 failure ticks respectively. See sibling `scripted/lift-student-cadence.jsonl`. |
| `pick_lift_spaced/ppo_warmstart` | T/E, `NEXUML_SO101_CHECKPOINT` and `NEXUML_SO101_RUN`; sibling `scripted/lift-{warm,jaw}-ppo.jsonl` | Resolved scenario matched the experiment and loaded all eight converted tensors exactly. At 262,144 frames, seeds 17/42/73: original clone → PPO 2/50, 1/50, 1/50; ±0.1 jaw clone → PPO 37/50, 8/50, 16/50 (mean 40.67%, range 16–74%). None met the 45/50 teacher screen. |
| `pick_lift_spaced/ppo_vision` | T/E, `NEXUML_SO101_MODEL=vision` for scoring | NexuLibrary `611d4ae`; front RGB and joint actor, object and clock critic-only. Seed 17, 262,144 frames, 13 approaches, eight grasp proxies, no lifts on 50 validation starts. All 6,000 failure ticks verified. The separate privileged clone matched its PPO initialization on 61,897 commands; this does not qualify a teacher. |
| `joint_reach/{ppo,imitation,evaluation}` | T/E, B; `imitation.py collect`, `fit`, `evaluate`; private `reports/robotics/so101/layout-regression.md` | Migrated; imitation 500 steps, 6/6 replay. PPO 262,144 frames per seed: 3/3, 3/3, 1/3 on three distinct transfer goals. |
| `joint_reach/{td3,sac}` | T/E, B, [off-policy runs](off-policy-results.md) | New; both continued 4,096→8,192 frames. TD3 transfer 0/3, 0/3, 1/3. SAC is additional joint-reach coverage. |
| `end_effector_reach`, `object_reach`, `pick_lift`, `pick_place`: each `ppo,evaluation` | T/E, B; `tests/robotics/benchmarks/so101_scripted.py TASK development OUT.jsonl` in sibling | New; four 4,096-frame PPO checks 0/1 each. Original IK 50, 48, 32, 20 successes /50 respectively. Level-wrist lift 47/50 development, 44/50 benchmark, 45/50 confirmation and 44/50 shifted. Reset contact audit flagged overlaps; see private `reports/robotics/so101/curriculum-controls.md`. No teacher qualification. Region is not a tray. |
| `pick_lift/{collect,act,lewam_vae,lewam_world}` | Sibling README, `test_so101_curriculum.py`, [lift evidence](lewam-results.md#picklift-capacity-comparison) | New. Two successful original scripted starts, 130 equivalent windows. ACT 16 updates; tiny and native LeWAM each resumed 8→16 in both stages. All three played headless and with Viser; [each scored 0/50](lewam-results.md#independent-lift-control) on v1. |
| `object_reach/ppo_vision`; `pick_lift/td3`; `pick_place/td3`; `cube_stack/{td3,sac}` | T/E/P, private `reports/robotics/so101/scripted/curriculum-smoke.jsonl` | 4,096 frames each, all failed development 166. Both playback modes passed. |
| `pick_lift_spaced/{ppo,td3,collect,evaluation}` | Private `reports/robotics/so101/curriculum-controls.md`, `scripted/lift-{spaced,cohort,state-validation,low-validation}.jsonl` | v2 IK qualified at 48/50 benchmark, 48/50 confirmation and 46/50 shifted. Scripted training successes 54/55→208/215→1,039/1,065, 8/8 validation. Readers matched 3,719→12,698→61,897 windows; first cohort with training brightness derivatives 6,971. All 26 failures excluded; six corrected ledger labels did not affect either expanded export. PPO/TD3 at 262,144 frames: 0/50 each for seeds 17/42/73, also 0/50 each with reduced exploration at seed 17. Four autonomous failures at collection seed 2200 stayed test-only; both readers matched 1,064 feedback dataset windows. |
| `pick_lift_spaced/act` | Private `reports/robotics/so101/curriculum-controls.md`, `scripted/lift-{act-validation,visual-validation,chunks-validation,views-validation,scale-validation,perturbation-check}.jsonl` | Seed 17, 54 demonstrations, 814 updates: front+wrist ACT 4/50, wrist ACT 1/50, ACT 16/4 and 8/2 scored 0/50 and 2/50. Matched pre-action rerenders (NexuLibrary `b99b059`): workspace+wrist 3/50, 224² front+wrist 0/50; both readers matched 3,719 windows per view. At 4,070 updates ACT scored 1/50 on 54, 8/50 with brightness copies, 12/50 on 208 and 9/50 on 1,039 (53% of an epoch). Below deployment target. CPU checkpoint and export actions matched after selective reset. Six native development resets verified lateral/brightness transforms and failure traces, not learned robustness. |
| `pick_lift_spaced/diffusion` | NexuLibrary `8e258a6`, `curriculum-controls.md`, `scripted/lift-{visual,ddim}-validation.jsonl` | Seed 17, 54 demonstrations, front+wrist DDIM 0/50 at both 814 and 4,070 updates. Resume via 3,663; all 276 optimizer counters advanced. CPU storage remapping and selective-reset export parity verified. Correct closes on expert states improved from 0 to 168/237, but the measured jaw stayed open at closest approach on all seven near passes at 4,070. No grasp or lift. |
| `pick_lift/smolvla`, `pick_lift_spaced/smolvla` | T, `smolvla.py CHECKPOINT PACKAGE`, E/P; private `scripted/lift-smolvla-validation.jsonl` | Both contracts tested. Released v2 base 0/50 versus adapted 3/50 on validation 9000–9049 (+6 points, paired bootstrap 95% 0 to +14). All 155 optimizer counters advanced 2,000→19,512→20,000. Isolated adapted package matched CPU checkpoint actions exactly over seven ticks with selective reset. Identical inputs, tokens and normalization; max change from base 1.85445. Decoded p95 92.49→94.82 ms exceeds 50 ms. Single instruction, below control target. |
| `pick_place_tray/{ppo,evaluation}` | Native tray, development 200–249, `scripted/tray-dev.jsonl` | IK 22/50. Separate from historical region. PPO smoke 0/1. |
| `pick_place/{collect,act,diffusion_policy,smolvla}` | Pending §§7–9 | Missing. No qualified placement teacher or visual transfer. |
| `cube_stack/{ppo,ppo_mixed,ppo_warmstart,ppo_vision,distillation,rsl_baseline,evaluation}` | T/E, B, historical [comparison](baseline.md#matched-so-101-control-comparison); native runner via sibling README | Migrated. Binary warmstart historically 25/50 and 26/50 confirmation. Mixed controller incompatible with that starter. No new teacher pass. |
| `cube_stack/{collect,act}` | C/T/E/P, B/D, private `reports/robotics/so101/curriculum-controls.md` | Migrated. 212 matching windows; standard 24 updates, Lance 12→24, converted checkpoint reload, 0/50. |
| `cube_stack/diffusion` | T/E/P, D, [viewing](viewing-results.md) | New; named `diffusion.py`, not catalogue `diffusion_policy.py`. 24 updates 0/1; resumed 36-step export played only. |
| `cube_stack/smolvla`, `multi_object/smolvla` | T then `smolvla.py CHECKPOINT PACKAGE`, E/P; B, [native parity](smolvla-results.md) | Migrated, paired runtime added. Single 2→4, paired 12 updates, 0/50 in each order; no adequate-budget quality pass. Paired stacking is not general multi-object control. |
| `cube_stack/{lewam_vae,lewam_world,lewam_action_only}` | T, calibration and export via sibling README, E/P, B, [stage identities](lewam-results.md) | Migrated and recovered on patched sources. Each 12→24; both controllers 0/50, forecasts worse than persistence. |
| `cube_stack/cosmo` | T, `cosmo.py CHECKPOINT PACKAGE`, E/P, B, [source, weights and parity](cosmo-results.md) | Migrated. Stack91 36→72; base, adapted and 72-update wrist ACT each 0/50. Original cubes release inaccessible. |
| `multi_object/{collect,export,evaluation,ppo,sequence_evaluation}` | `scripted/sequence-controls.jsonl` and `test_progress.py` in private reports and tests | Both scripted orders passed at 166 with matching instructions; SmolVLA failed both. Paired export verified 697 windows on a stock worker. Continuous placement then lift passed at 204 in 194 ticks. Subsequent zero commands failed after 280 ticks. |
| `cube_stack/{dagger,residual_rl,hil_serl}`, `multi_object/cosmo` | Pending §§8–11 | Missing. Corrections and residual control require competent policies. |

| Other workflow | Command / evidence | Status |
|---|---|---|
| `unitree_g1/locomotion/{ppo,distillation,evaluation}` | T/E, B, private `reports/robotics/unitree_g1/{layout-regression,velocity-comparison}.md` and `velocity-trajectory.jsonl` | Migrated. PPO 4,096 updates 47/50 falls vs RSL 1,280 updates 50/50; resumed to 4,160. Replayed original weights on the AutoData lock: 48/50 vs 50/50 falls, mean trajectory planar errors 0.931 vs 0.929 m/s and yaw errors 2.886 vs 3.734 rad/s. Same seeds, not new independent trials or whole-body motion tracking. Historical student 49/50 falls. [Teacher-free playback](viewing-results.md): PPO and student each ran 32 steps headless and with Viser, no completed episodes. |
| `unitree_g1/motion_tracking/{ppo,evaluation}` | NexuLibrary `80cfd8b`, `tests/robotics/benchmarks/stage_g1_tracking.sh`, `reports/robotics/unitree_g1/motion-tracking.md` | Native CPU check passed on Lab 3.0 with the maintained task, loader and self-collision reward staged from `dadafc68`. Verified handless USD, all 464 reference frames, 29 default-relative joint targets in radians (scale = 0.25 × effort limit / stiffness), seeded phase and joint reset, native termination flags and pre-reset errors. G1 selection 3 passed, 1 skipped (GPU velocity). First GPU comparison below. |
| `unitree_g1/pick_place/evaluation` | E, sibling `reports/robotics/unitree_g1/apple.md` | Native Pink/AGILE negative control, see below. |
| `unitree_g1/pick_place/act` | T only, `NEXUML_G1_DATA`; sibling `reports/robotics/unitree_g1/autodata.md` | Offline partial transfer (11.3). 50 Hz Lab IK-Abs, world-frame wrists, 14 hand and four base controls. Verified 1,642 dual-reader windows, parent separation, 259→518 CPU updates, 105 finite optimizer entries and exact pilot prediction parity. Right-wrist position beat the training mean, left worsened. Model p95 69.87 ms; all 1,074 timed calls exceeded 20 ms. No predicted pose executed. G1/placement/curriculum/Arena selection 105 passed, 13 skipped. |
| `pick_lift_spaced/lewam_world` | `NEXUML_SO101_LEWAM_OBJECTIVE=joint` or `action-only`; [matched results](lewam-results.md#separated-lift-matched-native-objectives) | Local patched sources. VAE 407→814, calibration on 3,252 training frames. Both objectives 814→4,070, export/reset parity passed, 0/50 lifts each. Joint lost to copy-last on all 32 grouped RGB comparisons and all 128 restored-state RGB comparisons. 9.3 remains open. |
| `unitree_g1/pick_place/{collect,smolvla,lewam_vae,lewam_world}` | Missing; [G1 feasibility](baseline.md#offline-policy-dependencies-and-g1-wam-feasibility) | Successful arm transfer pending. No new GR00T/SONIC. |
| Public capture, HDF5/Mimic, temporal transforms, curation, ordinary and episodic storage | D, [storage benchmark](baseline.md#local-storage-benchmark), `scripts/benchmark_episode_storage.py` | Historical timings use LeRobot 0.6.1. Current reader and conversion parity are separate. [G1 AutoData probe](#autodata-generation) below. No live input device or optional Cosmos Transfer qualification. |
| Local/Ray, spectator, independent snapshots, tutorial | [Viewer and worker checks](viewing-results.md), sibling tutorial `tutorials/10_episodic_cartpole.md` and `examples/cartpole_{episodes,imitation}.py` | Local process/Ray checks, full worker CartPole cycle and eight CLI spectator tests passed on worker ext4. Independent Arena jobs ran on different workers without time overlap. Distributed Ray Train remains open. |

### SO-101 distinct joint goals (12.1, 13.2, 13.3)

NexuLibrary `ea9617a` preserves the three default Arena goals and adds
50 validation goals (9000–9049), benchmark (11500–11549), confirmation
(11600–11649) and matched control/shoulder starts (11700–11749).
Verified 200 distinct nontrivial goals, balanced ±0.02 rad shoulder-pan
offsets, lane-selective reset and matching actuator targets. Arena,
joint task and placement tests: 96 passed, five skipped. Unmarked HDF5
training probes rejected all 1,750 held-out seeds before filtering.
These checks qualify suite construction only.

NexuLibrary `106afe1`, `c58f505`: four separate CUDA CLI runs on
9000–9049 completed all 50 goals each. Archived imitation reached 5,
seed-17 PPO 2, TD3 0 and short SAC 0. PPO and TD3 had 262,144 training
frames vs 8,192 for SAC. No method reached 48/50. Added opt-in
`joint_reach/continuous.py` to sample five independent target offsets
at training resets. All 35 joint and Arena tests passed.

NexuLibrary `8c832e7`: seed 17 at 262,144 frames per method reached
50/50 with PPO (mean 9.6 steps), 0/50 with TD3 and 0/50 with SAC.
Verified all six actor tensors per export and finite optimizer moments.
Only PPO met the repeat criterion. These results cover validation only.
`35f2824` adds training-only reward scaling for the matched replay
experiment; the default and evaluation rewards retain unit weight.

NexuLibrary `556b39b`: all three continuous PPO seeds passed 50/50
validation and 3/3 legacy goals each. Separate CUDA playback with the
legacy scenario completed 32 transitions per export. At training penalty
scale 3,000, SAC reached 50/50 and TD3 24/50 on seed-17 validation.
NexuML `e80abd64` retains native benchmark reports with TensorBoard;
verified the three native goal records and 87 CLI/Arena tests. The
optional MLflow logger was unavailable in the shared environment.

NexuLibrary `7027d5b` documents the joint workflow. A separate PPO
resume advanced 1,024→2,048 frames and 80→160 optimizer steps, changed
the actor and preserved the original export. Each continuous package
played 32 headless transitions. The seed-17 Viser scenario completed
120 steps across 12 episodes and closed its server. NexuLibrary
`84c41c4`, `2621efb`: TD3 target noise 0.05 reached 46/50 validation;
scaled SAC reached 50/49/50 but missed the legacy left goal on seed 42.
Neither recipe advances to reserved scoring.

NexuLibrary `fbcdd7a`: reducing TD3 target noise again to 0.02 lost
seven starts and gained none (39/50; −14 points [−24, −6]). Resuming
the 0.05 parent to 524,288 frames instead reached 50/50 and 3/3 legacy
on seed 17. Scaled SAC resumed to the same budget reached 50/50 and
3/3 on both 17 and 42, including the previous left miss. Checked parent
hashes, 100,000 replay rows, exported actor tensors, finite optimizer
moments and 32-transition playback. These are development results.

**12.1 passed** (NexuLibrary `96e0206`, `scripted/joint-ppo-reserved.jsonl`).
Continuous PPO used joint feedback and explicit goals. Each seed passed
all legacy targets and 50/50 benchmark, control and shifted shoulder
starts. Confirmation was 50/50, 50/50 and 49/50: seed 73 timed out on
11630. All 600 CLI attempts count. A separate seed-17 replay checked
measured resets and native holds on the same 200 conditions plus legacy.
See `reports/robotics/so101/curriculum-controls.md` for uncertainty,
performance and provenance. TD3 and SAC remain independent requirements.

Ray Jobs `raysubmit_5BrqqHku5FYBwEdg` and `raysubmit_DVA4QMrmxC3u6ZLm`
ran ACT fitting concurrently on workers `l74jt` and `lxl9g` (111,934
and 6,936 update targets; simultaneous GPU samples 33% and 24%).
`qmtqr` was running the released SmolVLA shard process at that time.
The first four direct attempts failed native setup before learning:
the private environment basename must be exactly 32 hexadecimal
characters. Retries used independent UUIDs without suffixes.

The released SmolVLA job `raysubmit_saXaYinmi2QKngRM` completed
five ten-start shards. Worker checks reported zero successful stacks
in all four prompt conditions (200 attempts, 24,000 ticks). The first
two adapted submissions timed out before supervisor startup; neither
produced a policy outcome. Large-cohort lift protocols for DDIM and
SmolVLA are in NexuLibrary `0045822` and `d2045d7`.

NexuLibrary `47d7bc8` adds separate ACT capture and fit scenarios for
pre-grasp and object reach. All 1,900 validation and scoring seeds were
rejected before successful-only filtering on an unmarked failed HDF5
episode. `8d6ba40` enables TensorBoard episode receipts for stage
evaluation and records nominal resets for paired comparisons. Task and
evaluation tests: 138 passed, 16 skipped. The ACT lift recipe is in
`96bc871`. Its seed-17 fresh CLI confirmation scored 40/50 versus
42/50 archived. That CLI run had no episode logger; retain the result
and compare instrumented runs before deciding 12.5.

The instrumented seed-17 ACT confirmation matched the archived count
(42/50) but changed six outcomes on matched starts: three gains and
three losses, paired difference 0 points [−10, 10]. Verified 960 failure
ticks and policy hashes. Receipt SHA-256
`8e1c969a40e1da6455f3f310c827b6180f8713ff7105c994fafbe44a8186e869`.
The first seed-42 attempt exhausted CUDA texture memory.

**12.5 passed on shared lock `13417fe7bcbb`** (unchanged since
`80422b70`). Rechecked all 750 archived ACT lift attempts and all
15 report-to-package identities. Fresh logged CLI confirmations scored
42/45/46 of 50 (seeds 17/42/73); 42 and 73 changed by +6 [0, 14]
and −2 [−10, 4] points. All 2,040 failure ticks checked, all starts
matched, all three exports played 120 transitions independently. See
`curriculum-controls.md`, “Independent separated lift” for hashes and
variation. Recheck compatibility if WAM integration changes the runtime.

Lift ACT transferred to object reach on 46/50 validation starts (first
screen without receipt) and pre-grasp on 8/50 (all 5,009 failure ticks
verified). Separate pre-grasp IK capture yielded 256/256 training and
8/8 test successes. Both readers matched all 5,720 windows.
Logged object reach on seeds 17/42/73 scored 46/47/48 of 50. Verified
matched initial states, policy digests, failure traces and 120 transitions
of playback per seed. Reserved scoring remains necessary.
NexuLibrary `b601366` adds push collection, ACT
and evaluation. All 250 reset contact checks passed after replacing
invalid narrow-strip layouts before scoring. All 2,050 held-out seeds
were excluded from training. Task, bounded PPO and evaluation checks:
146 passed, 16 skipped. These do not qualify learned control.

TD3 at noise 0.05 resumed to 524,288 frames on seeds 17/42/73:
each passed 50/50 validation, 3/3 legacy and 32-step headless replay.
Verified trainer state, parent hashes and exported actors. Reserved
evaluation and measured holds subsequently passed **13.2**: all 600
TD3 attempts succeeded across 12 independent CUDA CLI runs. Every
seed scored 50/50 on each suite (Wilson 92.9–100%); shoulder change
0 points [0, 0]. Seed-17 native replay verified all 200 lengths and
eight-tick holds plus three legacy goals. See the sibling's
`scripted/joint-td3-reserved.jsonl`, SHA-256
`1b68c0123ccbafc708b74b10c5eb4601d318e34546d3e80a332e56236575990a`.

**13.3**: all three resumed SAC exports at 524,288 frames passed
50/50 per suite in 12 independent CUDA CLI runs (600/600, Wilson
92.9–100% per suite). Shoulder change 0 points [0, 0]. Independent
seed-17 replay matched all 200 measured starts, lengths and holds plus
three legacy goals. Retained three incomplete GPU OOM runs separately.
Sibling `scripted/joint-sac-reserved.jsonl`, SHA-256
`d4892223ff8c3e2c980b4bb1841f13bfaa0167a260b609253b760a7cb855b684`.

The push sweep scored 23/50 vs neutral 0/50. All 12 camera recording
labels matched the measured no-lift and settling rule; command replay
matched 11/12 outcomes. Camera placement now shares the push layout
retry: the original sampler violated spacing on 24/200 region and
4/200 tray starts. Both camera tasks passed 250 reset checks each
after correction. Sibling regression: 149 passed, 16 skipped.

Push ACT seed 17 (`scripted/push-act-17.jsonl`) scored 10/50 → 9/50
on matched validation starts at 4,096 → 12,288 updates. Paired change
−2 points [−18, 14]. Checked optimizer and export parity, 9,720 failure
ticks and separate playback. Below 35/50; 12.4 remains open.

Larger push ACT (`scripted/push-large-act-17.jsonl`): 519 eligible
demonstrations from 1,024 attempts. At 12,288 updates, 18/50 versus
9/50 with 125 demonstrations (+18 points [2, 34]). After resume to
52,620, 23/50. Verified 47,700 windows and 7,080 failed ticks. Still
below 35/50; no repeats or reserved scoring.

NexuLibrary `d5a7ead` matches the push training window to the evaluation
chunk. Verified 24 action timestamps at 20 Hz and stride four; curriculum
tests: 55 passed, eight skipped. Ray `raysubmit_zCuZTx9aTCXgGWM5` used
the same 519 demonstrations and update budgets as the eight-command fit.
Longer push ACT (`scripted/push-long-act-17.jsonl`) scored 19→27/50.
At 52,620 updates versus eight commands, +8 points [−4, 20] on
identical starts. Verified 6,480 failed ticks. Below 35/50; 12.4 stays open.
Diagnostic replay `raysubmit_D5M4YwRUedR5Znk4` timed out before the
driver started while the GPU worker failed initialization. It produced
no score. The identical final actor was queued for local replay.
Local replay checked 26 matched starts and all 2,941 native ticks.
Four original failures succeeded in replay. Of 19 replay failures,
18 never entered the horizontal target radius and one reached it
for five consecutive ticks. None lifted the cube. Original
27/50 validation score retained.
An RGB/calibration prototype returned 926/926 position estimates
on the push test recordings, with 95th-percentile XY error
12.01–12.10 mm across synthetic brightness variants. Near-goal
errors reached 14.01 mm at the 95th percentile. This is observation
evidence; no learned push result changed.
Optional push inputs now share the RGB projection across recording
export and the simulator. The CPU smoke trained and reloaded a
24-command ACT package, matching the added observation across all
384 windows from both readers. On four CUDA resets the estimated cube
position stayed within 25 mm of native XY. Two Arena runs at gains
0.9 and 1.1 matched the goal vector recomputed from live RGB at each
observation. Both ran all 120 ticks with the one-update package;
neither settled the cube. Default train and evaluation contracts
still exclude the optional feature.
Recomputing from decoded video differed by up to 32.82 mm. Both
readers retain the vector computed from the original capture before
encoding; the simulator computes it directly from the live RGB.
Ray `raysubmit_2fBE9nqxRYadq4m7` timed out before the supervisor
started. All 16 original recording blocks and the cohort manifest
were recovered and hash-verified for the local comparison.
Both readers exported 47,700 frames with the exact 519/8 episode
split. Checked all frame identities and the first and last windows
of each episode for exact goal, action and padding parity.
Goal-aware ACT scored 23→22/50 at 12,288→52,620 updates versus
19→27/50 from the original 24-command actor. On identical starts,
paired changes were +8 [−6, 22] and −10 [−22, 2] points. Verified
both exports, 107 optimizer entries per endpoint and 6,600 failed
ticks (`scripted/push-goal-act-17.jsonl`). Final score below 35/50;
no repeats or reserved scoring.
From-scratch visual push PPO scored 0/50 after 262,144 native
frames on the same starts. Median peak cube travel was 50.0 mm.
Verified 6,000 failure ticks, both optimizers and exact actor
checkpoint/export parity (`scripted/push-visual-ppo-17.jsonl`).

The seed-17 qualified visual lift actor lifted on all 16 region
development starts, but settled none (`region-visual-transfer-dev.jsonl`).
Verified 2,560 failed ticks and retained the zero-shot comparison
for PPO transfer under the native region rewards.
The 262,144-frame PPO transfer finished with 16/16 lifts, three
releases after lift and 0/16 settled placements. Verified strict
initialization, native outcomes, optimizer state and exact export
parity (`region-visual-ppo-dev.jsonl`). No qualification from this fit.
On eight restored region development starts, the recorded suffix
settled 8/8; PPO settled 0/8, both with its own jaw commands and
with the jaw forced open. Handoff cube drift reached 14.61 mm across
branches. Verified 24 outcomes (`region-release-dev.jsonl`).

Forward stack transfer (`scripted/stack-transfer-17.jsonl`): strict
lift initialization and lower LR yielded 0/50 → 8/50 at 6,936 →
111,934 updates. More lifts than scratch (38 vs 26), fewer settled
stacks (8 vs 14, paired −12 points [−26, 0]). Reused the initial
checkpoint after an audit failure; verified both exports and 11,040
failure ticks. Below 30/50; no repeats or reserved scoring.

### G1 tracking comparison

NexuLibrary `7fa46bf` preserves the first 100 native rows. Stock job
`raysubmit_P8rRjKurc2TBy7SH` used the pre-split tracking factory and the
same handless asset. At 262,144 transitions, NexuML PPO lost tracking on
39/50 vs RSL-RL 38/50 (paired +2 points, 95% interval 0 to 6). All
losses were extremity height violations, not counted as falls. All 50
phases and 71-value initial states paired exactly. The 11 NexuML and
12 RSL-RL truncations started near clip end; neither proves a complete
spin-kick. Both playback modes reached 32 steps at 11100 and Viser
stopped. Separate continuation reached 266,240 frames and 4,160 updates.

Final job `raysubmit_5eWigbUH1fe16bnZ` used the committed scenarios
and shared lock `13417fe7…`. NexuLibrary `cd712e2` records the new fits,
optimizer checks, exact checkpoint/package action parity, changed resume
weights, both playback modes, timings and 100 rows. All initial states
and termination causes matched the first comparison. Mean duration was
21.42 vs 23.72 ticks (paired difference −2.30 [−4.14, −0.64]).
These repeated starts do not increase the independent sample size.

### Matched comparisons and feedback isolation (6.2)

NexuLibrary `c334f0c` measured both G1 tracking exports on the same
50 verified native reset observations, 20 timed CUDA calls per start.
RSL-RL JIT + clamp p50/p95/p99 .051/.063/.073 ms; NexuML policy +
adapter .240/.272/.294 ms. Neither exceeded 20 ms. These are warmed
action calls, not end-to-end loop measurements. The paired tracking
and velocity comparisons above report independent native failures,
not inferred competence. See also the [historical matched stack
comparison](baseline.md#matched-so-101-control-comparison) and private
`reports/robotics/so101/curriculum-v1.md` for goal and split definitions.

Rechecked all 1,600 unmarked SO-101 validation and scoring seeds including the closure recovery suites:
`source(..., "train", successful_only=True)` rejected each before
success filtering. All 1,073 distinct lift cohort IDs (1100–2164,
9100–9107) were disjoint from the 600 scoring IDs and 2200–2225.
The [separate feedback run](#lift-expert-selection-and-independent-conditions)
retained the failed trajectory and kept all six policy attempts test-only.
New controller quality and WAM prediction remain separate tasks.

## Source catalogue reconciliation

Relative to NexuLibrary `src/nexulibrary/robotics` at `5fc8b47`:

- `robots/so101/{robot,actions,sensors,reference}.py` and reference JSON
  installed; `robots/unitree_g1/robot.py` owns the current joint contract.
  Separate G1 `actions,sensors,controllers` modules are absent. `tasks/`
  has all listed modules including `motion_tracking`. `mujoco_humanoid.py`
  remains; `legacy.py` and `so101/` preserve old factory resolution.
- `models/{visual_actor,act}.py`, `models/{smolvla,lewam,cosmo}/` and
  `models/checkpoint.py` implement models and restoration. MLP and Diffusion
  use existing typed/public components, not private `mlp,diffusion_policy`
  files. `residual_policy` is gated. `training/{ppo,imitation,distillation,
  td3,world_action,rsl_baseline}.py` are present. TD3/SAC use public objectives;
  no duplicate private trainers or `dagger,hil_serl,residual_rl` modules.
- `data/{recording,scripted,datasets,export}.py` handle capture including
  policy sources; no standalone `teacher`. Curation and augmentation use
  public data paths. [Teleoperation](#simulated-controller-capture) uses
  `data/teleoperation.py`; private `autodata` is missing.
  `evaluation/{reaching,manipulation,progress,locomotion,conditions,forecast}.py`
  cover the current catalogue; conditions, public metrics and forecast
  replace separate `robustness,metrics,world_prediction` filenames.
  See the sibling README migration map for legacy entry points.

The private suite keeps `robots/test_so101_{identity,native}.py` and
`integration/test_{isaaclab_so101,mujoco_humanoid,so101_imitation}.py`.
Model and data checks are in placement, forecast and imitation tests,
not separate `models/` and `data/` directories. All four original benchmark
scripts and both fixtures remain under `tests/robotics`; the scripted and
counterfactual runners are additional. Historical `reports/physical-ai`
and both robot-specific report directories remain distinct.

Public ownership follows §1 of the catalogue: `library/src/nexuml_library`
contains the algorithms, native environment bindings, Arena and LeRobot
adapters. The shared policy, learner, evaluator and playback entry points
are in `src/nexuml`. See [replay checks](off-policy-results.md) for
Pendulum, single-learner Ray and unsupported distributed configurations;
[viewing checks](viewing-results.md) cover train/evaluate spectators,
offline snapshots and separate playback. Native asynchronous execution
and multi-rate policy composition remain conditional on control quality.

Keep the remaining quality, delivery and hardware tasks open. Validate with
`openspec validate add-episodic-physical-ai-learning-workflows --strict`.

## Lift expert selection and independent conditions

Task 7.4 qualifies the separated lift **IK collection expert only**.
The three baseline seeds and four single-factor screens per state method
produced zero successful lifts in 700 validation attempts (50 per run).
See private `scripted/lift-variants-validation.jsonl` for the six new
arm-range, horizon and reward runs. Even nine seconds yielded no lift.
Per `curriculum-v1.md`, no variant passed the nonzero validation criterion
for repeats or 1M/5M/10M frames. No larger-budget result or progression
to harder learned control is claimed. The revised scripted task exceeded
the independent teacher floor on both reserved suites and the shifted set.

Separate demonstration initialization (NexuLibrary `ad183c8`) produced
0/50 as a clone and 2/50 after 262,144 PPO frames on the same validation
starts. The paired change was +4 points [0, 10]. All 11,760 failure ticks
were checked. This triggers repeats, not teacher qualification. See
`scripted/lift-warm-ppo.jsonl` for the individual outcomes. For scratch
state versus visual PPO see `scripted/lift-paired-ppo.jsonl` (`56176c8`):
24 versus eight grasp proxies, but neither achieved a single lift.

`scripted/lift-ray-conditions.jsonl` records baseline PPO-17 dispatched
through two separate local Ray GPU workers at 262,144 frames / 64 batches.
9000 and 9001 both failed with complete 120-tick traces. One GPU serialized
the workers; supported cluster concurrency remains open.

### ACT repeats on validation, not the reserved suites

NexuLibrary `d24fcca`, `scripted/lift-repeat-validation.jsonl` and
`curriculum-controls.md`. On 208 demonstrations, 4,070 updates, seed
17/42/73 scored 12/50, 20/50 and 14/50. Same 50 validation starts,
unweighted mean **30.67%**, range 24–40%. Four starts succeeded with
all three policies, 18 with none. No seed selected. Verified matching
resolved configurations except seed/output, actual optimizer LR 0.0001,
105 optimizer counters per repeat, exact selective-reset export parity,
both repeat state hashes and 66 complete repeat failure traces. The
80% nominal lift target remains unmet.

NexuLibrary `bef2c01`, `scripted/lift-three-epochs.jsonl`: three full
epochs on 1,039 demonstrations (23,037 updates, 5.66× compute by step
count) improved seed 17 from 9/50 to 22/50 on the same starts. Paired
difference +26 points [12, 40]. Of 28 failures, 15 reached the grasp
proxy without lifting. All 3,360 failure ticks and CPU selective-reset
checkpoint/package parity verified. This is validation, not qualification.

NexuLibrary `ac8f4d8`: seeds 42 and 73 reached 39/50 and 40/50.
Three-seed mean 67.33%, range 44–80%. Rechecked all 150 outcomes,
5,880 failure ticks, 105 optimizer slots per run, matching configs
except seed/output and selective-reset parity. Two missed the validation floor.

NexuLibrary `ab7fb61`, `scripted/lift-46074.jsonl`: continued all three
from their 23,037-step parents to 46,074 updates per `b6a00d7`. Verified
105 changed tensors and finite optimizer states each, selective-reset
parity and 5,160 failure ticks. Validation 33/50, 44/50, 30/50; mean
71.33%, paired change +4 points [−6, 14]. Eleven lifts failed the dwell
requirement. Two seeds missed 40/50, so reserved ACT suites remain closed.
Excluded the incomplete 38,395-step seed-17 continuation.

NexuLibrary `8379498` and `e51ca1b`: reran `so101_lift_clone.py` on
the recorded cohort in original HDF5 iteration order. Both jaw label
scales reproduced all 61,897 normalized states and labels, then the
clone and converted initialization byte-for-byte after 4,800 CPU updates.
Initial SHA-256: `83887a12…` (±1) and `7230f3e6…` (±0.1).

NexuLibrary `67d1dd6`, `scripted/lift-jaw-million.jsonl`: three fresh
jaw-balanced fits at 1,048,576 frames reached 42/50, 35/50 and 43/50
on validation. Mean 80% versus 40.67%, paired change +39.33 points
[30.67, 47.33]. Verified 8,192 updates per optimizer, eight changed
actor tensors per fit, three worker ledger digests and 3,600 failure
ticks. No seed reached the 45/50 teacher screen. See also [stack visual
PPO and language playback](viewing-results.md#stack-visual-ppo-and-language-playback).

NexuLibrary `f4f0aa0`, `scripted/lift-jaw-five.jsonl`: 5,001,216 frames
per seed yielded 50/50, 49/50 and 49/50 on validation. Mean 98.67%,
paired gain +18.67 points [11.33, 27.33] vs the million-frame runs.
Verified 39,072 updates per optimizer, eight changed actor tensors per
fit, three ledger digests and 240 failed ticks. All three passed the
validation screen.

NexuLibrary `83ebe10`, `scripted/lift-teacher.jsonl`: the same three
privileged PPO exports passed the reserved v2 benchmark (50, 49, 50),
confirmation (49, 50, 50) and signed lateral shift (47, 50, 49), each
out of 50. Control scores were 49, 50, 45. Paired lateral effect +1.33
points [−2.67, 5.33]. Checked all 600 starts against the contact-audited
reference, all 1,365 failure ticks and separation from the 1,073 recorded
cohort. This qualifies state teachers for lift, not visual deployment.

Fresh CLI confirmation on lock `13417fe7` matched all 150 initial states
and outcomes (49/50, 50/50, 50/50), including the 120-tick timeout on
10436. Separate headless playback completed 120 transitions per export.
See sibling `curriculum-controls.md#reserved-state-teacher-qualification`
for commands and digests. Final runtime and G1 PPO still needed for 13.1.

The 1,039-demo SmolVLA lift adaptation at 20,000 updates scored 2/50
on validation, versus 0/50 released and 3/50 with 54 demonstrations.
Paired changes +4 [0, 10] and −2 [−10, 6] points respectively. Verified
155 Adam states, exact selective-reset export parity and 5,760 failure
ticks. See `scripted/lift-smolvla-large.jsonl`. Missed the repeat floor.

Stack development (`9720d3b`) compared four scripted variants on
the same 50 starts in both orders. Only 6–11 starts succeeded in both
orders per variant. With a short level carry, 42/44 attempts succeeded
below 20° jaw-to-face mismatch and 0/45 at ≥25°. These 400 attempts
are diagnostic only.

NexuLibrary `9f13549`, `scripted/lift-paired-development.jsonl`: matched
250 development trials at 250–299, seed 17. PPO-262144 control/lateral
37/50 each (five gains, five losses); ACT-23037 control 27/50, lateral
and brightness 28/50 each (five gains, four losses each). Verified
initial-state pairing, package digests and 11,160 failure ticks. All
paired intervals included zero. No held-out robustness claim.

Separate feedback job `raysubmit_5GKtDw3jeWZkM7T8` reloaded the seed-17
privileged PPO package. All six policy attempts (2204–2209, five lifts
and one timeout, 405 rows) stayed test-only. Three scripted successes
(2201–2203, 175 rows) supplied training data. Both readers matched all
580 ACT windows. Independent `raysubmit_z5AyUBZQjXjjJqrA` verified all
six policy HDF5 digests, processed targets against the joint-limit and
binary-jaw mappings, pre-step observations against initial and previous
post-step measurements, and calibration for both cameras. Both readers
agreed exactly on decoded RGB, actions, padding and all other tensors.
Compared each valid eight-command window prefix, state, velocity,
calibration, targets, timing, instruction, provenance and outcomes with
the raw captures. See sibling `curriculum-controls.md` for source hashes.
These collection starts do not replace the validation or benchmark suites.

NexuLibrary `3d9a10f`: ACT stride 4 → 2 at fixed 46,074-update weights
reduced validation success from 71.33% to 56% (27, 36, 21 of 50),
paired −15.33 points [−23.33, −8]. Verified first-two-command parity,
changed replanning, all 150 outcomes and 7,920 failure ticks.

NexuLibrary `21c5f12`: stride 4 → 8 at the same weights preserved the
first four commands and changed the fifth. Sustained 36/38/33 of 50
respectively, mean 71.33%, paired 0 points [−10.67, 10.67]. Verified
150 outcomes and 5,110 failure ticks. End the stride screen; retain four.

NexuLibrary `777c1c0`: the final stride-four continuation to 69,111
updates scored 37, 45 and 47 of 50 on validation, mean 86% (74–94%),
paired +14.67 points [6, 23.33] versus 46,074. Verified all optimizer
counters and moments, selective resets, package hashes, 150 outcomes
and 2,375 failure ticks. End this budget series. Seed 17 missed the
40/50 minimum; the reserved suites stay closed for these models.

NexuLibrary `52278b9`: averaging 105 parameters within each seed across
the three budgets, with 89 identical buffers, scored 38/41/41 of 50.
Mean 80%, paired −6 points [−14, 2.67] versus final parents. Verified
150 outcomes and 3,600 failure ticks. Seed 17 still missed 40/50.

NexuLibrary `fc50f4a`, NexuML `4ba1cd82`: self-contained ACT exports
with five-channel arm overlap sustained 45/45/46 of 50 on 9000–9049.
Mean 90.67%, paired +4.67 points [−2, 11.33] versus final parents.
Verified identical weights, two-lane selective reset, exact external
blend parity on fixed inputs and 1,680 failure ticks. Six outcomes
differed from the exploratory simulator runs. All passed validation.

The same exports passed independent separated lift. Seeds 17/42/73
sustained 44/44/42 on benchmark, 42/42/47 on confirmation, 47/44/45
on control, 46/40/43 on lateral and 44/44/43 on brightness, each out
of 50. Verified 750 outcomes, 11,047 failure ticks and contact-audited
starts. Paired lateral and brightness changes were −4.67 [−12, 2] and
−3.33 [−8.67, 0.67] percentage points. See sibling
`scripted/lift-overlap-reserved.jsonl`. This qualifies ACT for simulated
lift correction. Strict initialization from the trainer checkpoint on
a different recording subset restored 194 tensors including eight
normalization buffers. Fresh Adam had no state and LR 0.00001.
Twelve CPU ticks including selective reset matched the deployed package
within 1.49e−8 with identical jaw signs.

NexuLibrary `b404390`, `12cdc8c`: 64 matched ACT/PPO starts gave
59 autonomous and 63 takeover successes (five gains, one loss).
Checked 7,277 commands and retained 1,532 eligible teacher frames from
63 successful suffixes. The 1,000-update IK-only control scored 47/50.
See `scripted/lift-correction-round1.jsonl` and `scripted/lift-ik-control1.jsonl`.
This measures scheduled simulated assistance, not human intervention
or improvement after repeated aggregation.

NexuLibrary `f56511b`: `so101/pick_lift_spaced/act_correction.py`
matched the experiment scenario exactly before CPU smoke overrides.
The CLI restored 194 tensors with no mismatches on 1,102 training and
eight validation episodes (62,962/467 windows). Two updates advanced
105 Adam entries, changed 102 parameters and preserved the original
eight normalization buffers. Checkpoint and exported policy matched
over 12 two-lane ticks including selective reset, with identical jaw
signs. Seven focused tests passed. This smoke does not score a round.

NexuLibrary `60feef5`: the full round-one audit matched all 63,429
windows across readers and verified exact IK and teacher-suffix membership.
After 1,000 updates, validation sustained 45/50 versus 45/50 original
and 47/50 IK-only. Verified 600 failure ticks, parameter changes,
normalization and export parity. The 40/50 continuation criterion passed.

NexuLibrary `8a55178`: on the second 64 matched resets, the round-one
student scored 62/64 and simulated takeover scored 60/64 (two gains,
four losses). Verified 128 distinct layouts across rounds, 1,548
eligible commands from 60 successful suffixes and 416 excluded teacher
commands. This clears the second collection floor, not the student
comparison or human intervention requirement.

NexuLibrary `fbfaadf`: repeated aggregation verified all 64,977 windows
across both readers, including 1,162 training episodes and eight
validation episodes. Both chains restored their own 194-tensor parent,
kept original normalization and passed selective-reset export parity.
Corrected ACT and IK-only each scored 47/50 on 9000–9049, with two
paired gains and two losses (0 points [−8, 8]). The repeat decision
uses the separate comparison on 9400–9449.

NexuLibrary `3582230`: on 50 fresh matched layouts, seed-17 corrected
ACT sustained 47 lifts versus 41 original and 46 IK-only. Verified all
150 outcomes and 1,920 failure ticks. Paired gains were +12 points
[2, 22] and +2 [−4, 10] respectively. Both net gains were positive,
so repeat both rounds separately for seeds 42 and 73. The IK-only
interval includes zero. Human interventions remain unverified.

NexuLibrary `8817623`: seed 42 supplied 62 then 60 successful teacher
suffixes. Both readers matched 64,505 cumulative training windows and
467 validation windows after round two. On the same 50 fresh layouts
as seed 17, corrected ACT scored 47 vs 46 original (+2 points [−4, 10])
and 44 IK-only (+6 [0, 14]). Neither comparison establishes improvement.

Seed 73 added 61 then 60 successful automatic correction suffixes.
Verified 64,405 cumulative training windows by seed and length, 467
validation windows, four strict loads and matched starts. Corrected
versus IK-only validation: 45/45 then 48/47 out of 50. The first
fresh baseline process exhausted CUDA texture memory before reporting.
After recovery, seed 73 scored 46/48/46 out of 50 (original/corrected/
IK-only), with 1,200 failed ticks verified (`scripted/lift-correction-fresh-73.jsonl`).
Across all three training seeds, automatic corrections reached 142/150
versus 133/150 original and 136/150 IK-only. Paired 95% intervals over
50 shared layouts: +6 points [1.33, 11.33] and +4 [0.67, 7.33],
respectively. Human intervention and SAC evidence remain open in 11.1.

NexuLibrary `8926c26`: trained an independent five-action arm residual
over frozen seed-17 ACT for 262,144 frames. Both PPO optimizers advanced
six entries each to 2,048 steps; all moments finite. Checkpoint
`35487070caec7362ab846d48ec318c2f11d0fadc560840c3470ca7687187a510`
and package `e33fb844472c828940b4df9a98051d14f8415ae07fd59ee5acd0e4fdfd9063a3`
matched on all actor tensors. Training and Arena composition agreed
within 1e−6 over 12 recorded ticks on two lanes including a selective
reset. Maximum absolute normalized arm change 0.007172; jaw unchanged.
NexuLibrary `9edfc45` records all 300 independent validation attempts in
`scripted/lift-residual.jsonl`. Frozen → corrected successes out of 50:
nominal 44 → 43 (four recoveries, five losses), control 46 → 42 (3/7),
lateral 43 → 45 (6/4). Verified all 4,371 failure ticks and signed shifts.
PPO scores only its bounded arm corrections, never the ACT chunk.
Task 11.2 qualifies the method and comparison. Nominal net gain failed
the repeat criterion; retain frozen ACT.

NexuLibrary `14100ba`, `fc50f4a`: on 550–599 shallower stacking
targets scored 42 and 40 paired wins versus 44 unchanged. On 650–699
descent tolerances 12/6/3 mm each scored the same 47 paired wins.
No variant improved over its control. See `scripted/stack-depth.jsonl`
and `scripted/stack-descent.jsonl` for all 600 attempts.
NexuLibrary `b02af44`: abrupt, six- and ten-tick lift ramps on
700–749 each sustained the same 45/50 paired stacks. All three
lost two cubes in 97 carries and aborted three lifts. No advance.

NexuLibrary `ea5eb70`: on 750–799 the nearest face scored 47/50
paired stacks. Switching to the adjacent face above +40° or +30°
scored 43/50 or 38/50. Reverse 764 changed even without switching
in the +40° run. Neither variant advanced.

On 15 selected outward slips, reopening and recentering the jaws
improved stack successes from two to nine (eight recovered, one lost).
Verified all 30 attempts in sibling `scripted/stack-closure-selected.jsonl`.
This permits a fresh development comparison, not teacher qualification.

On 800–849, closure recovery reached 45/50 paired versus 44/50
unchanged (+2 points [−4, 10]). Two retries recovered failures;
one untriggered start regressed. The 850–899 recheck passed at 49/50
versus 47/50 (+4 points [0, 10]). All three retries succeeded, adding
two paired successes. See sibling `scripted/stack-closure-recheck.jsonl`.

NexuLibrary `870668b`: independent closure recovery passed both orders on
49/50 benchmark, 48/50 confirmation, 49/50 control and 48/50 lateral
starts. Audited all 400 attempts, including contacts and six retries
(`scripted/stack-closure-reserved.jsonl`). The integrated controller
repeated all 50 reverse recheck outcomes with 47 identical durations.
This qualifies scripted supervision, not learned stacking. Paired capture
now accepts `--spaced` for scripted and instruction-conditioned policies.

NexuLibrary `4e5ac2c`: 61/64 collection starts at 2600–2663 succeeded
in both orders. Excluded both orders of the three incomplete pairs;
kept all eight validation pairs at 9300–9307. Verified alignment on
14,442 raw ticks and exact LeRobot/Lance agreement on 13,916 windows
with 50-command targets. Only the two canonical instructions were
recorded. See `scripted/stack-paired-cohort.jsonl` and `curriculum-controls.md`.

NexuLibrary `a2a0ce9`, `c83249a`: forward-only separated ACT uses
the forward member of each accepted pair, with no instruction index.
LeRobot and Lance matched all 6,967 eight-command windows against
6,165 training and 802 validation frames, including padding and source
membership. Curriculum, residual, placement and Arena selection:
123 passed, 13 skipped. Dataset parity does not qualify learned stacking.

NexuLibrary `e5a59b4`: forward ACT on 61 demonstrations scored 0/50
at both 2,312 and 6,936 updates. Reconstructed all 12,000 failure ticks.
Four early lifts, three release proxies and no final lifts. Verified
105 finite Adam entries at each endpoint, 105 changed state entries
and selective-reset export parity. No repeats or scoring-suite use.
The next comparison changes coverage with 1,024 fresh forward attempts,
an equal-update endpoint and a nine-pass endpoint. Task 8.4 remains open.

NexuLibrary `8102319`: 987/1,024 eligible forward demonstrations,
100,299 matching reader windows including validation. Seed 17 scored
0/50 at 6,936 updates and 14/50 at 111,934 (+28 points [16, 40]).
Verified optimizer continuation, reset parity and 10,320 failure ticks.
Of 38 final grasp proxies, 26 led to lifts and 14 to completed stacks.
Nonzero success warrants the planned repeats, but 14/50 misses the
30/50 per-seed requirement for independent scoring.

Both concurrent Ray repeats completed. Verified all 300 validation
outcomes across seeds and endpoints, recovering the empty seed-73
dashboard log from the worker volume. Final scores 14/19/23 of 50;
mean 37.33%, paired +36.67 points [28, 46] over 6,936 updates.
All miss the forward-stack floor. See `stack-large-act-repeats.jsonl`
and its checkpoint, export and report digest file in the sibling.

G1 velocity (`6c76d00`): 50 paired native resets matched root pose and
velocity, with signed body joint offsets and unchanged hands. Verified
four command boundaries and first-tick rejection. This checks scoring
only. Rechecked rejection of all 2,350 held-out SO-101 seeds on an
unmarked failed training episode before successful-only filtering.

G1 tracking (`59d7375`): CPU Newton verified frame-zero starts on
50 matched control/offset pairs, including root and joint velocities,
signed joint offsets and the first reference advance. Full-clip success
still requires 464 ticks without native failure.

G1 PPO scale (`06d324b`, `reports/robotics/unitree_g1/ppo-scale.md`):
verified all 200 validation rows, saved actors and optimizer counters
at 2,097,152 and 16,777,216 frames. Falls decreased from 49 to 9,
but every survivor missed both command bounds. Every full-clip trial
failed extremity height by tick 50. Both tasks scored 0/50 at each
budget. No repeats or reserved scoring; 12.12, 12.13 and 13.1 stay open.

G1 follow-ups (`a809673`, `f2816ff`): 295/464 motion frames exceeded
the default-offset action envelope. Verified reference-relative targets
against the current observed command and soft limits; zero corrections
scored 0/50. The independent yaw-rate training probe verified command
observations and finite rewards across 310 ticks in 32 CUDA lanes.
Reference-relative PPO (`raysubmit_KRm66gERGsUiX5wR`) scored 0/50
at both budgets. The final policy failed by tick 73 of 464 on every
start. Verified 100 outcomes, both actor exports and all 14 optimizer
entries. Below 40/50; 12.13 remains open.
Direct yaw-rate PPO (`raysubmit_MRvbbHQPeuAQQVb4`) scored 0/50
at both budgets. Falls fell from 26 to 19; every final survivor
missed both velocity limits. Verified 100 outcomes, restoration,
optimizer counters and both exports. No repeats; 12.12 stays open.

Zero entropy bonus (`raysubmit_GsYYWnDrSebFhjxJ`): 0/50 at both
budgets. All 50 final episodes survived 1,000 ticks, but minimum
planar/yaw errors 0.433 m/s and 0.541 rad/s exceeded both limits.
Verified 100 outcomes, restoration, both actor exports and all 14
optimizer entries. No repeats or reserved scoring.

Fourfold tracking weights (`raysubmit_cGcqDQdYUrJM43JK`): 0/50
at both budgets. Final episodes stayed upright, but mean yaw error
increased +0.366 rad/s [0.294, 0.443] versus zero-bonus PPO on shared
reset seeds. Verified the full 100 native outcomes. 12.12 stays open.
Both recovered checkpoints matched their exported actors and retained
all 14 finite optimizer states after resume.
The paired G1 command probe verified 48 outcomes. Keeping commands
visible reduced planar error by 0.043 m/s [0.019, 0.075] versus
masking; yaw change +0.049 rad/s [−0.046, 0.165]. Both actors
survived all starts and neither met both command limits.
On eight separate development starts, the zero-bonus actor's mean
forward speed stayed below 0.12 m/s in every command segment.
Actual versus masked yaw error decreased by 0.161 rad/s
[0.042, 0.321], but neither mode passed any start. Verified 16,000
native ticks and 33.30% normalized action saturation with commands.
Widening the action target scale to 0.375 rad failed the soft-limit
check before scoring. See `velocity-command-signed-dev.jsonl`.

Camera reach (`dffafe8`): 300 pre-grasp validation outcomes, 42/42/43
to 49/50/48 out of 50 after resume, all final playbacks passed.
Independent jaw-frame and dwell replay reproduced all 100 seed-17
outcomes across both tasks. Three object-reach successes differed by
one tick.

**12.2 qualified** (NexuLibrary `a37a0ef`): ACT using joint positions
and front/wrist images held the pose 75 mm above red within 2 cm and
10° for five consecutive ticks. Across 15 fresh CUDA CLI evaluations,
748/750 passed (`scripted/pregrasp-reserved.jsonl`). Seeds 17 and 42
passed all 250 each. Seed 73 passed 49/50 benchmark and brightness,
50/50 confirmation, control and lateral. Verified 150 distinct nominal
layouts per seed, paired starts, package hashes, completion events and
both 120-tick timeouts (11816 and brightness 12018). All per-seed
floors passed. Separate playback completed for each export.

Object reach lift transfer scored 679/750 (`scripted/object-reach-transfer.jsonl`).
Seed 42 missed benchmark (41/50 vs 43 required). Checked all 8,520
failure ticks: 45 never reached 2 cm, 26 missed the five-tick hold.
12.3 remains open. Dedicated open-jaw capture yielded 229/256 eligible
training and 8/8 successful test episodes.
`ad4fca4` reserves 13900–13949, 14000–14049 and 14100–14149
for dedicated fits. Verified 250 contact resets and training exclusion.
Curriculum and evaluation tests: 77 passed, 9 skipped.

Dedicated object reach (`scripted/object-reach-dedicated-17.jsonl`):
both readers matched 7,967 windows. Seed 17 improved 13→29/50, below
43/50 and lift transfer's 46/50. Restarted interrupted evaluation
with identical weights, verified 6,960 failure ticks and playback.
No repeats or fresh scoring for that fit.

Second-round corrected lift ACT transferred to object reach without
further fitting (`scripted/corrected-object-validation.jsonl`). All
three passed validation (46/50, 50/50, 50/50) and separate playback.
Against the original lift actors, +3.33 points [−0.67, 7.33] over
50 shared layouts. Verified all 480 failure ticks. Independent jaw-center
replay checked 2,348 ticks and reproduced all 50 seed-17 outcomes;
four completion times differed by up to seven ticks.

12.3 passed on fresh `camera-2` starts (`scripted/corrected-object-reserved.jsonl`):
benchmark 44/45/47, confirmation 47/48/47, control 48/45/46,
lateral 45/44/46 and brightness 47/49/47 out of 50 for seeds 17/42/73.
All exceeded the respective 43/38 floors. Verified 695/750 successes,
native events, contact and source-pose checks, package identities,
Wilson intervals and 6,600 failed ticks. Paired lateral and brightness
effects were −2.67 [−8, 2] and +2.67 [−2, 8] points. Preserved the
incomplete seed-17 lateral staging failure before a full rerun.

Forward stacking `5721b7d` adds a
24-command scratch comparison with matched training and evaluation
windows (51 curriculum checks passed, eight skipped).

Forward 24-command ACT (`scripted/stack-long-act-17.jsonl`) reached
0→20/50 versus eight-command scratch 0→14/50. Paired final +12 points
[0, 26]; 18/30 failures never reached lift. Verified both exports
and 9,600 failed ticks. Below 30/50; no repeats or reserved scoring.
Replanning every eight ticks instead of four with the same 194 tensors
scored 16/50 (−8 points [−22, 6]). Verified 4,080 failure ticks and
playback (`scripted/stack-stride8-act-17.jsonl`); 12.8 remains open.
`679b6c7` also aligns continuous sequence training and scoring windows
(52 curriculum checks passed, eight skipped).

Full camera captures (`ad4fca4`, sibling `curriculum-controls.md`):
reconstructed all 792 push, region and continuous sequence labels.
Eligible training episodes: 125, 244 and 139 of 256 respectively.
Push 4579 succeeded at truncation and was excluded. Test successes:
2, 8 and 5 of eight; retain all attempts. Both push readers agreed on
12,240 windows. These are demonstration results only.
Tray reconstruction matched another 264 attempts: 210/256 eligible
training successes and 8/8 successful test episodes.

Region ACT (`scripted/region-act-17.jsonl`) passed 3→7/50 after
4,096→12,288 updates. Both readers matched 28,706 windows. Verified
14,400 failure ticks and separate playback. Below 35/50; 12.6 open.

Tray ACT (`scripted/tray-act-17.jsonl`) improved 0→6/50 at the same
budgets (+12 points [4, 22]). Restarted all 50 final attempts after
CUDA texture exhaustion with identical weights. Verified 25,700 windows,
15,040 failed ticks and playback. Below 35/50; 12.7 open.

NexuLibrary `3d5e179` aligns configurable horizons for region and tray
training and evaluation (54 curriculum tests passed, eight skipped).

Region ACT with 24 commands (`scripted/region-long-act-17.jsonl`)
scored 2/50 versus 7/50 with eight at 12,288 updates. Resuming to
31,268 raised success to 11/50 (+18 points [8, 30] versus its parent).
Verified identical starts, 13,727 failed ticks and playback. Below
35/50; 12.6 remains open.

Tray ACT with 24 commands (`scripted/tray-long-act-17.jsonl`) scored
2/50 versus 6/50 with eight at 12,288 updates. After resume to 27,851
it reached 14/50 (+24 points [12, 38] versus its parent). Verified
identical starts, 13,440 failed ticks and playback. Below 35/50;
12.7 remains open.

Strict lift initialization (`cea4748`, 54 curriculum tests passed,
eight skipped) with a lower learning rate reached 4→21/50 region
placements (`scripted/region-transfer-act-17.jsonl`). At 12,288 updates
versus scratch, lift rose 16→39 and placement 7→21 (+28 points
[10, 46]). Verified 12,000 failed ticks and playback. Below 35/50;
12.6 remains open.

Tray transfer (`scripted/tray-transfer-act-17.jsonl`) reached 4→14/50.
At 12,288 updates versus scratch, lift milestones rose 11→34 and
settled placements 6→14 (+16 points [2, 30]). Verified identical
starts, 13,045 failed ticks and separate playback. Below 35/50;
12.7 remains open.

Larger placement captures ran concurrently on separate Ray GPU workers.
Verified 32 CUDA blocks, 1,024 distinct attempts each and native dwell.
Region retained 953 episodes (108,835 ticks), tray 871 (102,355).
These are demonstrations, not learned placement scores.

Larger placement ACT (`scripted/{region,tray}-large-transfer-act-17.jsonl`):
region 15→27/50 and tray 16→25/50 on identical starts. At the
shared 12,288-update budget versus smaller transfer, −12 points
[−30, 6] and +4 [−8, 16], respectively. Verified both reader totals,
194 loaded tensors, all 200 outcomes and 18,720 failed ticks.
Both missed 35/50; 12.6 and 12.7 stay open.
Recovered both trainer and export packages per task and verified their
hashes, restored optimizer and exact update budgets. Diagnose release
misses separately on already scored validation starts.
Measured replays verified 25 identical starts and all 3,691 ticks.
Region reproduced 12/12 outcomes; tray reproduced 10/13. Across
the 20 replay failures, 16 never entered the target with a previously
held cube and open jaws, and four never met the held-and-open
requirement. Original scores retained; no qualification change.
Scripted delivery after a learned grasp scored 10/16 versus 8/16 for
region and 8/16 versus 7/16 for tray. Initial poses matched; handoff
states differed. Both paired intervals include zero. No learned
qualification change.

Continuous sequence (`ba2c262`): validated 250 resets, scripted
29/50 uninterrupted successes, 5/8 camera pilot successes and both
signed blue displacements measured at tick 150 with a subsequent
successful hold. Curriculum and evaluation tests: 76 passed, 9 skipped.
Both readers matched 29,234 windows. Seed-17 ACT scored 0/50 at
4,096 and 12,288 updates (`scripted/sequence-act-17.jsonl`). Red
placement rose from three to nine; all nine retained placement and
kept green within tolerance but missed the blue hold. Verified 27,766
failure ticks, restoration, both exports and separate playback.
Below 25/50; no repeats or reserved scoring. 12.11 remains open.

At 24 commands, sequence ACT still scored 0/50 at 12,288 and
30,849 updates. Red placements fell from 13 to seven after resume.
Verified all 28,000 failure ticks, both exports and separate playback
(`scripted/sequence-long-act-17.jsonl`). Neither endpoint advanced.

Diagnostic replay with blue telemetry (`fdcefe7`,
`scripted/sequence-blue-replay-17.jsonl`) matched 150 initial states.
All 27 red placements occurred by tick 140, but just one was followed
by a blue approach. That attempt (9019, 24 commands, 30,849 updates)
completed at tick 246 despite failing originally. Verified 41,720
failure ticks and both scripted recovery shifts. Original scores stand;
12.11 remains open.

`735c344` also added independent
reverse-order camera collection, ACT and scoring; the first Ray job
timed out before starting. Neither is paired instruction evidence.

Reverse ACT (`scripted/reverse-act-17.jsonl`) recovered the 1,001-demo
cohort and 6,936-update checkpoint after two log-stream failures.
Both readers matched 101,650 windows. Blue-on-red validation rose
from 2/50 to 11/50 at 113,463 updates (+18 points [6, 30] paired by
seed; initial poses unavailable). Verified 10,440 failure ticks.
Below 30/50; 12.9 remains open.

Reverse ACT with 24 commands (`scripted/reverse-long-act-17.jsonl`)
reached 2→15/50 on identical starts. At 113,463 updates versus eight
commands, +8 points [−6, 22] paired by seed. Verified 9,908 failed
ticks; 25 of 35 final failures missed lift. Below 30/50; no repeats.

Wider forward ACT (`9496cbc`): verified that only the model and
feedforward widths changed in the resolved training scenario.
Ray `raysubmit_Sjy6W8Sv9KQpHXpc` timed out after 900 seconds before
the driver started. All three available GPUs were allocated; another
worker failed initialization on a missing NVIDIA persistence socket.
This attempt produced no training or task result.

Retry `raysubmit_uidsRpFS9P9cDUnr` completed. Wider forward ACT
(`scripted/stack-wide-act-17.jsonl`) scored 3→12/50, versus 20/50
for the narrower final model (−16 points [−32, 0] paired by seed).
Verified 10,200 failed ticks; 27 of 38 final failures missed lift.
Below 30/50; no repeats or reserved scoring.

Forward ACT transfer (`f42bf4c`): the CPU CLI smoke on the smaller
forward split loaded 194/194 seed-17 lift tensors and resumed one to
two updates. All 105 optimizer counters advanced, 102 parameters
changed from lift and eight normalization buffers matched the parent
in both directions. The 987-demo run must establish stack quality.

Paired SmolVLA: released and 20,000-update policies each failed all
200 physical validation attempts across 50 matched layouts and four
instructions. Neither achieved a grasped lift. The 86% lower offline loss did
not translate to control. See NexuLibrary `stack-smolvla-validation.jsonl`
and `curriculum-controls.md`; 8.5, 12.10 and 13.9 stay open.

Large-cohort Diffusion Policy (NexuLibrary protocol `0045822`):
seed 17 sustained 7/50 then 12/50 lifts, versus 22/50 and 37/50
for ACT without overlap on the same starts. Verified 276 optimizer
entries, exact reload parity and 9,720 failure ticks. Repeat criterion
met but 13.8 misses its 40/50 minimum. Repeats 42/73 sustained
4→19 and 1→11 of 50. Verified 19,800 further failure ticks and all
four export identities (`scripted/lift-ddim-large-repeats.jsonl`).
Three-seed final mean 28% vs matched ACT 86%, paired −58 points
[−66.67, −48.67]. No reserved scoring.
On 16 matched development seeds, arm-command overlap left the
69,111-update seed-17 Diffusion Policy at 2/16 with the same two
successes. Checked all 32 outcomes and 3,300 failure ticks
(`scripted/lift-ddim-overlap-dev.jsonl`). No larger overlap run.

Wrist-only ACT (`scripted/lift-wrist-large-17.jsonl`): 1,039 demos,
23,037→69,111 updates, 35→38/50 versus two-view overlap 45/50
(paired −14 points [−28, 0]). Verified both exports, matched windows
and 3,240 failed ticks. Below 40/50; no repeats or reserved scoring.

Visual refinement (`1701d0a`): both PPO and distillation loaded all
eight original visual actor tensors exactly from the seed-17 student.
Verified 32 lanes and distinct 4,096/128-frame batches. Curriculum
tests: 47 passed, eight skipped. No qualification from initialization.

NexuLibrary `6fbb64a`: paired SmolVLA reached its 2,000-update resume
point. Verified 155 optimizer entries and 122 changed model entries
against the released base; all 345 frozen VLM entries matched exactly.
NexuLibrary `2f93ac1`: resumed to 20,000 updates. All 155 Adam
first moments and 122 model entries changed; the four-prompt export
matched all 84 checkpoint action values across a selective reset.
Released-model scoring exhausted GPU memory during Arena texture
creation. No partial score counted. Verified the five 40-condition
batches resolve to the original 200 conditions without omissions.
Physical instruction success remains unqualified.
On 48 matched recorded stack windows, adapted SmolVLA reduced
first-four jaw sign errors from 108/192 to 23/192 and normalized arm
error from 0.05614 to 0.03679. Adapted arm error remained highest at
reset. This sampled the commands the policy would execute before
replanning; it does not change the closed-loop 0/50 result for each
prompt. See `scripted/stack-smolvla-prefix.jsonl`.
An open-jaw IK approach increased the number of development attempts
with at least 50 mm peak rise from 1/16 to 6/16 (paired +31.25 points
[6.25, 56.25]). Native stacks changed from 0/16 to 1/16
([0, 18.75] points for the gain); the one success was assisted.
Matched starts, weights and all 3,748 ticks verified. See
`scripted/stack-smolvla-approach-dev.jsonl`.

NexuLibrary `3140aac`: matched GPU loss on 1,596 held-out frames fell
from 1.074212 (released) to 0.356289 (2,000 updates) to 0.150408
(20,000). Both steps improved all 16 canonical episode/order means
across eight paired layouts. Each evaluation loop took 43.54–44.29 s
excluding setup. This measures offline adaptation only; 8.5, 12.10
and 13.9 still require autonomous instruction-specific success.

NexuLibrary `21901f9`: `NEXUML_SO101_SUITE=validation` selects
9000–9049 through the ordinary manipulation scenarios. Verified nine
task/model combinations without Isaac imports. Paired separated Arena
supports two or four prompts per reset and independent playback order
selection (`NEXUML_SO101_SPACED=1`). Placement, curriculum and Arena
selection: 118 passed, 13 skipped. This checks configuration, not
physical instruction-following quality.

At development seed 450, the same four-prompt SmolVLA package
(`9b9e5e6d74f7e2f4cda6ed423ddec8c17b3b86e9134bbbbdac0be87a2b4d45cb`)
ran all four orders for eight headless playback ticks apiece. Arena
verified instruction, order and policy context on 1,440 ticks across
control, +10 mm red shift and +10% brightness, checking both cameras
on the first tick of each prompt. All 12 attempts timed out on this
single matched layout. No physical instruction success.

NexuLibrary `42eb315`: the qualified seed-17 PPO teacher succeeded on
219/224 collection starts and 8/8 validation starts. Verified all 8,869
raw ticks and both readers on 8,269 eligible windows. The five failed
attempts remain in raw storage only.

On the 288 validation frames, all three 2,048-update front-camera
students reduced arm MAE versus the 64-update student on every
recording. Jaw sign disagreements fell from 70 to 11/12/29 for seeds
17/42/73. Independent Arena validation still yielded only 16/16/1
sustained lifts per 50 starts. See sibling `scripted/lift-student-errors.jsonl`.

Fresh front-camera students at 1,048,576 visits and 8,192 updates
scored 34/32/33 sustained lifts per 50, mean 66% versus 22% at 2,048
updates (paired +44 points [34.67, 53.33]). Verified frozen teacher,
changed exported students, six teacher-free playback runs and all
5,795 failure ticks. No seed passed 40/50. Sibling ledger:
`scripted/lift-student-million.jsonl`.

NexuLibrary `8960513`: final 4,194,304-visit students scored 42/36/45
of 50 (82% mean, paired +16 points [8, 24] versus 8,192 updates).
Verified 32,768 Adam updates each, frozen teacher, changed exports,
six teacher-free playback runs and all 3,166 failure ticks. All reached
the grasp proxy; 15 never lifted and 12 lost dwell. Seed 42 missed
40/50. Budget series finished; no reserved scoring. See sibling
`scripted/lift-student-final.jsonl`.

Visual PPO refinement (`c21cbd7`): 1,048,576 extra visits from the
seed-17 student dropped validation from 42/50 to 0/50, −84 points
[−94, −74]. Verified optimizer counts, eight changed exported tensors,
separate playback and 6,000 failed ticks. No repeats or reserved scoring.

Distillation refinement (`scripted/lift-visual-refine-distillation-17.jsonl`)
reached 47/50 without the teacher, versus 42/50 before refinement
(paired +10 points [0, 20]). Verified all 8,192 updates, unchanged
teacher, exported student, 360 failed ticks and separate playback.
Repeats 42 and 73 (`scripted/lift-visual-refine-distillation-repeats.jsonl`)
improved from 36→45 and 45→48 of 50. Verified both teacher-free
exports, playbacks and 678 further failed ticks. Three-seed validation
rose from 123/150 to 140/150 (+11.33 points [4, 18.67] paired by
reset seed). All passed validation.

13.5 passed without teacher access (`scripted/lift-visual-refine-distillation-reserved.jsonl`).
For seeds 17/42/73, benchmark 48/46/48, confirmation 48/45/44,
control 46/48/47, lateral 44/48/47 and brightness 46/47/45 out of 50.
Verified 697/750 successes, native events, paired starts, Wilson
intervals, package identities and all 5,636 failed ticks. Lateral and
brightness effects were −1.33 [−4.67, 2.67] and −2 [−6, 2.67] points.
Isolated reload of each student produced finite six-channel commands
from front RGB, joint positions and velocities without a teacher package.

Visual PPO follow-up (`482166d`): the original seed-17 student had
Gaussian scales 0.416–0.721 on eight synthetic input probes. Verified
0.02 initialization with bit-identical deterministic actions, strict
reload and unchanged means. A training-only attempt rejected the
evaluation logger override before fitting; retained the failed log.
With that override restricted to evaluation, seed 17 scored 50/50
(`scripted/lift-visual-low-ppo-17.jsonl`) after 1,048,576 PPO visits.
Verified all native completion events and separate playback. Paired
by reset seed, +16 points [6, 26] versus the student and +100 [100, 100]
versus PPO with inherited scales. Repeats 42/73 scored 47/50 and 49/50
(`scripted/lift-visual-low-ppo-repeats.jsonl`). Across training seeds
123→146/150, +15.33 points [8.67, 22] by shared reset seed. Verified
isolated actor inputs, completion events, separate playback and all 395
failed ticks.

13.4 passed (`scripted/lift-visual-low-ppo-reserved.jsonl`). For seeds
17/42/73, benchmark 47/47/47, confirmation 49/46/45, control 46/48/49,
lateral 45/46/46 and brightness 45/48/43 of 50. Verified 697/750
successes, contact references, paired starts, native events, Wilson
intervals, package identities and all 6,217 failed ticks. Lateral and
brightness effects were −4 [−10.67, 1.33] and −4.67 [−10.67, 0.67]
points. Actor inputs are front RGB and joint positions/velocities;
separate playbacks are retained.

NexuLibrary `21c4935` exports the parent student directly when a run
directory is supplied. The resolved scenario matched the training
wrapper. Verified the documented overrides and all 12 visual lift and
corrected reach suite selections. `c841d11` records initial poses for
single-order stack validation. Curriculum tests: 54 passed, eight skipped.

Seed 17 demonstration initialization: 2,520 offline updates yielded
4/50 sustained lifts. After 2,048 online updates the student reached
12/50, below the uninitialized 16/50 (paired −8 points [−22, 6]).
Verified strict weight transfer, unchanged teacher, export, teacher-free
playback and 9,999 failure ticks. See `scripted/lift-student-initialized.jsonl`.

Repeats 42/73 scored 9/14 before online training and 20/16 afterwards
out of 50. Across three seeds, 32% online mean versus 22% without
initialization (+10 points [1.33, 18.67] at equal visits, extra offline
updates). Audited 300 outcomes and 26,688 failure ticks. No reserved scoring.

NexuLibrary `c92e0df` slices successful, terminated teacher suffixes
before windowing. A four-episode fixture derived from IK recordings
verified 106 identical eight-command windows in both readers, correct
takeover observations, padding, rejection of a held-out failure and
an inconsistent mask. This checks data handling only, not recovery.

NexuLibrary `57a62a4`: ACT on these PPO demonstrations at 4,070 updates
scored 19/50, 22/50 and 31/50 (48% mean). Paired gain versus ACT-208
IK +17.33 points [7.33, 26.67]; different training starts and durations.
Verified 150 outcomes and 9,360 failure ticks. No seed met 40/50.

## G1 partial workflow transfer (11.3)

NexuLibrary `b06d19c`, `91efc2e`, `711a1a8`, `250742c`: reused the
arm demonstration → split by parent → native ACT → held-out command
evaluation recipe on Lab G1 pick/place. The catalogue above and sibling
`reports/robotics/unitree_g1/autodata.md` cover the native mapping,
timing and four recordings from one held-out motion. The benchmark
reproduced every ACT metric. Against the generation USD, 914/1,124 first
commands exceeded finger limits (maximum 0.079 rad); even recorded hand
targets exceeded limits by up to 0.00101 rad. The transfer ends at offline
evaluation. No closed-loop competence or moving WBC qualification.
Apple-to-Plate below remains a separate native control; velocity and
tracking use different contracts. Defer G1 VLA/WAM and corrective fits.

## Independent G1 manipulation scoring (6.1)

NexuLibrary `cd1fd35` extends the same Arena evaluator used for SO-101.
The exported hold reproduced 100 × 23 recorded commands from 43 measured
joints. Two fresh processes at seeds 250/251 gave identical seeded
300-tick apple/plate trajectories and native timeouts; CLI confirmed
0/2. Separate reset fixtures verified native placement at tick 5 and
drop below −0.25 m at tick 1. Floor contact alone was a timeout. No
fixture counts as learned success. See sibling `reports/robotics/unitree_g1/apple.md`
for commands and hashes. The native head recording below remains separate
from scoring, as do [playback and media](viewing-results.md). G1 velocity
and tracking use their native Isaac metrics, not invented Arena tasks.

## G1 Pink/AGILE timing

Repeated the [pinned recorder](baseline.md) with Arena `e03955f8`, 30
warmup ticks, native reset and 100 fixed hold commands. CPU ONNX model
SHA-256 `c8e30ec353bbba464298aeb051963cee17e1f1a484081c726ebb1d7513570da6`;
simulation `cuda:0`, 200 Hz physics, 50 Hz commands and head RGB.
Instrumented nested calls, synchronizing CUDA around action processing
and at step completion. Times include instrumentation; do not add rows.

| Scope | p50 / p95 / p99 ms | Above 20 ms |
|---|---|---:|
| AGILE session.run | 0.131 / 0.147 / 0.215 | 0/100 |
| Pink + WBC process_actions | 2.397 / 3.208 / 5.334 | 1/100 |
| Recorded env.step | 58.200 / 73.247 / 79.306 | 100/100 |

Native reset called AGILE once. Hidden, cell and last-action norms
changed from 1.0435/3.2343/0.9016 to zero without explicit intervention.
Pink returned to warmup, both navigation flags false. The 23 commands
per tick were constant; AGILE clips latent actions at ±6. All 4,300
processed targets equaled joint targets and were within named limits.
Measured pre/post positions aligned exactly across ticks; maximum finger
limit overshoot 1.09e−7 rad rounded up. HDF5 SHA-256
`3fafd4e4226fda6b5bc5208eb6433f5b5b2ade30c699c01282ce75cdba523e6d`.
Unsuccessful hold, 16.26 wall ticks/s.

Separate asynchronous hold probe (NexuLibrary `da49089`, `apple.md`
and `apple-hold-timing.json`): CPU policy every five simulated ticks,
50 Hz Pink/AGILE. Verified queued cancellation, rejection of an in-flight
pre-reset result, cleared recurrent state, tick and wall expiry, and all
4,300 applied targets. Of 100 ticks, 58 used fresh results and 42 used
the identical recorded hold. Controller p95 2.681 ms (one miss), full
tick p95 33.846 ms (100 misses against 20 ms). No real-time pass or
compatible learned G1 WAM producer; 3.6 stays open.

On the synced `13417fe7…` interpreter, the pinned workflow's unmodified
`tools/simulation/check_arena_recording.py --dataset g1_wbc_agile_pink=hold.hdf5`
accepted the 100×23 commands and 100 head frames (640×480). Both initial
wrist targets matched the measured poses exactly. Against recorded target
poses, maximum position error was zero and rotation matrix error was
5.96e−8. Receipt SHA-256 `aa64295e3917ee796a511dc86a6e2d5b96fa2eb588a3ff46d93f0f3b59442f4a`.

Before any simulator import, `arena.mimic_actions.require_action_width`
with `rank=2` accepted the hold and rejected every episode in the
SO-101 lift training capture (3,372 six-command rows), SO-101 annotated
stack (676 eight-command rows) and G1 AutoData training capture (1,036
32-command rows). This checks the upstream Pink input boundary only.
Width alone cannot establish compatible command semantics. Upstream
`test_arena_{episode_boundaries,locomotion_path,recording_validation}.py`:
48 passed, including wrong rank and quaternion convention checks.

The [pinned workflow's embodiment table](https://github.com/nvidia-isaac/GR00T-E2E-Reference-Workflow/blob/eb48c112abbf712b8fc6046e750effe24361528e/docs/reference/development.md)
distinguishes 23-value Pink recording commands from 43 converted joint
targets and 50-value joint-mode evaluation actions. The published model
groups are 31 state / 35 action values. The dataset listing at `36234f4b`
contains converted LeRobot metadata; unauthenticated `meta/modality.json`
returned 401. Neither the listing nor the converted target format proves
access to aligned Pink supervision. LeWAM's two SO-101 cameras and
Cosmo's wrist and absolute arm targets cannot directly drive this head
camera and pelvis-frame wrist interface. No compatible asynchronous WAM
producer was identified. The separate asynchronous probe exercised
freshness and cancellation only with a constant hold.

## Native recording coverage

For 4.3, the [separate feedback run](#act-repeats-on-validation-not-the-reserved-suites)
combines scripted IK and trained PPO in one fully simulated dual export.
The 580-window check covers every frame of all nine episodes. Only IK
supplies supervision there. The earlier diagnostic PPO stack export
contains 18 training and two test successes with 12 failures retained
separately. Training-only brightness derivatives, [virtual controller
capture](#simulated-controller-capture) and [native AutoData](#autodata-generation)
are separate cohorts, not additional independent lift demonstrations.
The later [qualified teacher](#lift-expert-selection-and-independent-conditions)
is a privileged state PPO on separated lift. Its support does not extend
to stacking. Human demonstration evidence remains outstanding under 5.4.

NexuLibrary `16d7fcd` and `91901aa`: the face-aligned stack controller
scored 45/50 paired development starts, 44/50 on repeat. On separated
benchmark/confirmation it achieved 47/47 and 45/49 forward/reverse
successes respectively, but only 44/50 **both** on each. Control 47/50,
lateral 46/50 paired. All 400 reserved attempts had matched starts and
no initial cube–robot or cube–cube penetration. Do not scale paired
supervision: both nominal results missed 45/50. See the private
`reports/robotics/so101/scripted/stack-spaced-reserved.jsonl`.

NexuLibrary `cc57070`: on 400–449, unchanged paired stacking scored
47/50, measured grip correction and extra settling each 46/50. Neither
improved on unchanged, so neither advanced to qualification. See the
300 matched attempts in `scripted/stack-servo.jsonl`.

NexuLibrary `57a62a4`: on 500–549, −14/−18/−22 mm offsets gave
46/47/44 paired wins out of 50. Select −18 mm for the fresh development
check only. All 300 attempts are in `scripted/stack-inward.jsonl`.

NexuLibrary `1248a93`: −18 mm reached 48/50 paired on 450–499
versus 47/50 at −14 mm. On fresh 10600/10700/10800 suites it scored
44/43/45/45 paired out of 50 (benchmark/confirmation/control/lateral).
Both nominal scores missed 45. See `scripted/stack-{recheck,fresh}.jsonl`
for all 600 attempts. Paired training remains blocked.

NexuLibrary `5aae8cd`, `multi_object/{collect,export}.py`:
`raysubmit_Qse5JbA49tfgspMf` verified historical capture in both orders
on 166–167 and 9308–9309, including an abort. All 876 raw ticks
passed target and state alignment. Kept only 166 for training and both
validation pairs, including the failed forward 9309. Both readers matched
697 eight-command windows, calibration, labels, padding and raw actions.
Locally both SmolVLA readers matched all 472 fifty-command windows on
166/2530 without Isaac. Reusing the same reset group across splits failed
before publication. This checks data handling, not teacher quality.

`raysubmit_yb72RFX7yxwuWzCE` captured 16/16 successful independent
collection starts, 2210–2221 train (433 ticks), 2222–2225 test (145).
`raysubmit_hMSkw8dPXXcph2cN` checked all 16 raw digests and 578 windows
against both readers including calibration, command provenance, rewards,
outcomes and padding. The earlier mismatch was source ordering (`#10`
before `#2`), resolved by matching seed and frame, without changing
the data. See NexuLibrary `reports/robotics/so101/curriculum-controls.md`
and `scripted/lift-feedback.sha256` beside it.

For scheduled corrections, `raysubmit_XDaBynw3EesaVXqz` evaluated the
earlier seed-17 state PPO and the qualified teacher on identical pre-step
observations. The teacher took over at ticks 5/15/25/40, twice each on
2230–2237. Seven native successes and one timeout were retained. Raw HDF5
SHA-256 `09219479eec4b27abcaa5f187d0ca1add5e0d63e250c0df213d0272005bd1c26`.
The first scratch exporter attempted to mutate a frozen source. Rebuilding
it with validated curation in `raysubmit_zBWaR6tyq92JnCJ3` preserved all
415 two-command windows across LeRobot and Lance. Of 245 teacher ticks,
165 were on successful episodes. All rows remained test-only, including
the 80 teacher ticks on the timeout. `raysubmit_wpyW3fDsCLLtZGWY` checked
processed joint targets, pre/post measurements and calibrated RGB against
the same raw file. These scheduled policy interventions do not establish
human input, correction benefit or DAgger training.

NexuLibrary `22cacab`, `raysubmit_6vdYHe2JCP2ccYrf`: installed
`python -I -m nexulibrary.robotics.data.export OUTPUT --test RAW`
reproduced the 415/245/165 counts from the original verified HDF5.
Both readers preserved the proposal, correction, exact executed action,
per-tick eligibility, reset identity and final padding. All transitions
remain eligible for dynamics and reward analysis. CPU curriculum,
placement and HDF5 regression: 93 passed, 13 skipped. Task 8.1 covers
available simulated sources; live input is unavailable as detailed below.

Task 2.1 concerns capture, not teacher selection. The same manager recorder
uses the native step clock, bounded episodes and named sensor paths. See
the [diagnostic PPO teacher](baseline.md) (20 successful, 12 failed stack
attempts), v2 IK cohort and autonomous PPO/TD3/ACT feedback above. The
PPO-17 seed 2200 recording was rechecked against the package digest and all
120 transitions using `tests/robotics/benchmarks/so101_capture_alignment.py`.
It timed out. `test_native_recording_exports_frames_actions_and_outcomes`
passed including camera replay, invalid clock rejection and dual export.

NexuLibrary `566f0a7` repeated the four controller checks below with
`frames/privileged/object_positions` separated from the measured state
and camera inputs on both robots. These tensors remain in raw HDF5 only.

## Simulated controller capture

NexuLibrary `5fc8b47`, source checkout on the shared interpreter:

```bash
PYTHONPATH="$L/src" HF_HUB_OFFLINE=1 NEXUML_RUN_SIMULATOR_TESTS=1 OMP_NUM_THREADS=2 \
  "$P" -m pytest -q "$L/tests/robotics/integration/test_simulated_controllers.py"
```

Four passed. Isaac Capture retargeted virtual tracked controller snapshots
with an identity anchor, including tracking loss and reset. PhysX ran
two failed attempts per robot at seeds 166/167. Four active ticks per
attempt, excluding paused frames. Native pre-reset finalized both outcomes.
Fresh processes restored the relative initial states and replayed all 16
commands, matching joint targets, measured positions, rewards and end flags.
Standard LeRobot and Lance matched all test-only rows, including calibrated
RGB, actions, processed commands, joint targets, pre/post positions and
metadata. See `configs/robotics/README.md` for the operator entry point.

Device correction: setting `cfg.sim.device` alone did not constrain Kit.
A replay probe logged `cuda:0` and missed a joint-target check by reaching
1.19e-5 rad error. NexuLibrary `12c35fc` explicitly passes `device=cpu`
to the launcher. All four fresh capture/replay processes logged CPU
physics; all four tests passed again with rendering enabled.

- SO-101 IK-Abs: 20 Hz, front/wrist 96², base-frame pose and proportional
  jaw. Eight processed values retain the pose and convert jaw to radians;
  six applied targets. Capture uses absolute joint angles, not policy offsets.
- G1 locomanipulation: 50 Hz, head 640×480, 32 commands (two wrist poses,
  14 hand and four base controls). Reordering the 43 processed Pink/hand/AGILE
  targets by native joint name matched all 43 articulation targets exactly.
  These commands are not motion tokens or direct locomotion policy actions.

No robot or external actuator connection. No mapped `/dev/input` or USB bus,
`XR_RUNTIME_JSON` or active OpenXR manifest here. Task 2.4 covers virtual
integration; **human demonstration proof remains blocked** under 5.4.
Neither replay nor virtual input establishes manipulation success.

## AutoData generation

Tested unmodified [AutoData 0.2.0](https://github.com/isaac-sim/AutoData/tree/d2ac720d909690956ac4f6aeb6b24fdc48555500)
first from source with the shared interpreter, then installed from the
candidate lock. Upstream `autodata_tests/interfaces` passed
86 embodiment and 126 task/datastream tests. The upstream annotated G1
DexMimicGen fixture (SHA-256 `c6fe0cea6e240ed0deb952378265d3d5bbe2ed92808a1120a51c47bd0cd0b04d`)
has five successful source episodes, 1,244 finite 32-value commands and
one `idle_right` transition per episode. Using `g1_ik_abs.yaml`, both
absolute wrist targets matched recorded matrices within 1e-6. Converting
back preserved the 14 interleaved hand and four base commands exactly;
maximum pose matrix round-trip error was 5.97e-7 or less. These are IK
inputs, not measured joint motion, AGILE targets or new human demonstrations.

From that source root with the Kit launch environment and source root on
`PYTHONPATH`, the upstream single-environment CPU case failed before reset:

```bash
python scripts/generate_dataset.py --env_name IsaacContrib-PickPlace-Locomanipulation-G1-Abs \
  --alg dexmimicgen --task_descriptor autodata_examples/tasks/g1_pick_place.yaml \
  --embodiment autodata_examples/embodiments/g1_ik_abs.yaml \
  --input_file autodata_tests/test_data/annotated_dataset_g1_pick_place_dexmimicgen.hdf5 \
  --output_file "$OUTPUT/generated.hdf5" --generation_num_trials 1 --num_envs 1 --device cpu --viz none
```

`register_environment_for_run` imports the Franka rope example even for
this registered Lab task. Locked Arena `e03955f8` rejects it:
`AssertionError: FrankaRopeIKEmbodiment must set registry_name in its class body`.
AutoData references Arena `c7edf3a9`; its release/0.2.0 `4cdb6501` has
the same generator and environment registration sources as the tested main.
This blocks the upstream CLI. The registered G1 task can instead use the
upstream `setup_env_config`, `build_datastream`, `setup_async_generation`
and `env_loop` directly. No change to AutoData, Isaac or Arena sources.

On CPU PhysX, one no-camera attempt failed in 220 ticks. A separate
camera-enabled seed-1 run from all five parents produced F/F/S/F/S.
Native success and final `step_success` agreed on all five. Both readers
matched all 1,147 test-only rows (483 success, 664 failure) including
decoded 640×480 head RGB, 32 commands, 43 processed targets and pre/post
positions. At 50 Hz, the first measured positions matched the initial
state, each later measurement matched the preceding post-state, and
the previous-action observation matched the preceding command. Hand
targets matched all 14 corresponding processed values. These are generated
attempts, not operator demonstrations or a learned policy evaluation.

```
generated.hdf5        c337a95cf231f8d0dbeb65dd70b2726276acb92d4047c3e8a3e9a8bcb28ab91c
generated_failed.hdf5 50766081d029ad718eeb3da4eee9a97c8125e3bfde8db1a116a716b9858282c3
```

Separating the parent pools (`demo_0`, `demo_4`) and run seeds (3101,
4101) produced 4/4 and 2/4 successes but **identical initial states**
on all eight attempts. Object XY was always (−0.35, 0.45) m. Reject
this as a test of generalization to new physical starts.

NexuLibrary `tests/robotics/benchmarks/g1_autodata.sh` repeats the split
with a native uniform object XY reset (±5 mm per axis). Eight distinct
initial XY pairs matched the first observations exactly. Source `idle_right`
first rose at frames 124 and 138 respectively (zero-based). Training:
four successes × 259 steps. Held out: S/F/F/F × 281 steps. The standard
and Lance readers agreed on all 2,160 rows, including decoded RGB and
split assignments. Timestamps were reconstructed at 50 Hz. The lineage
maps exported episodes 0–3 to training and 4–7 to test, retaining the
attempt indices in each native success/failure file. This tests the split
and generation path, not policy quality or generalization from one parent.

```
train/generated.hdf5       5b4ae5b1ea79ea87788b4a34bff517418aedcf4375de65e9532eb8721183083e
test/generated.hdf5        db7b73a3ce7041f86213b219de05ce9ae2b5c46d432f326c5421c36668ecc00f
test/generated_failed.hdf5 88c4a5e138dbe891e909059201ed289dca15712ddc6cef3f8fd6ab87f13a851a
```

The fixture was already annotated. The Lab 3.0 G1 task exposes policy
observations but no `subtask_terms.idle_right` for upstream automatic
annotation. The stock generated recorder omits camera calibration and applied
articulation targets. The extended recorder captured both on a separate
eight-attempt rerun. After disk exhaustion during conversion, the installed
environment exported the preserved HDF5 files. Both readers matched all
2,160 rows; the 43 applied targets matched processed targets after joint-name
reordering. Success counts were again 4/4 and 1/4.

Fresh generation and conversion using installed AutoData (`1ea53ec` in
NexuLibrary) reproduced the counts and both readers matched 2,160 rows.
Independently checked eight distinct starts, attempt labels, moving camera
poses and all 43 applied channels. SHA-256:

```
train/generated.hdf5       a129d61d3a362e6a45ece58332346d48dac5ac2d8bd91b8d5565a3e63fee3141
test/generated.hdf5        7d7e077687f455fa2e0f006c3d7cbc7ecee402ab22cdcd4414e75a75adab1a63
test/generated_failed.hdf5 95d151e5ef3a72bcc4c7d7a2daa5ee014d48804c0540881a5969a9635d6bc4c1
```

The [compatibility matrix](https://isaac-sim.github.io/AutoData/main/pages/quickstart/compatibility_matrix.html)
does not validate single-arm rigid MimicGen on Newton. On CPU PhysX,
`tests/robotics/benchmarks/so101_autodata.py` exercised the upstream
`absolute_pose` adapter with native `ee_frame_pose_in_base_frame` terms.
The stock world-frame gripper observations are not base-frame IK commands.
The reconstructed gripper world position matched within 1e-6 m. Across
eight virtual commands the maximum component error was 5.97e-8, applied
joint-target error 4.06e-6 rad and measured position error 4.77e-7 rad.
Neither virtual attempt activated `grasp_1`, `stack_1` or `grasp_2`.

### Native automatic annotation on CPU PhysX

The separate three-cube IK-Abs source uses a common tool point 100 mm
along local −Z for the gripper IK and measured frame. Five attempts at
166–170 lasted 338/354/338/248/354 ticks. Only 166 and 168 succeeded,
both at zero-based frame 337. AutoData replay accepted those two and
rejected all three failures. Commands and every recorded initial state
field matched exactly. `grasp_1 → stack_1 → grasp_2` boundaries were
42/171/220 and 42/161/220. Source SHA-256
`707b33fdd82964f5d6a48e8e49ee24290c1d65813f15e435432870e84864ef2b`;
annotated `1bca7266bb020f9bbb12052f8abf7698c919a711cd33e8675a999247d9560345`.
Broad reset MimicGen failed 4/4. Local independent ±2 mm XY variation
around each parent yielded 1/4 train and 1/4 test successes in a
low-dimensional probe. This does not qualify a stacking teacher.
The low-dimensional probes used annotated input `92232cbc96a36c489231311a585212a3db40e8435825649b97adfa3be607b6f2`;
all datasets matched the later `1bca7266…` input, which also records seeds.

On G1 the separate `object_lifted` signal uses Isaac's `object_is_lifted`
at 0.7996 m, 100 mm above nominal start. It does not claim to reconstruct
`idle_right`. Native replay accepted original demos 0, 1, 2 and 4 and
rejected 3 for missing final success. The first crossings at 84, 84, 84
and 109 matched the exported signals; all four ended in success and
preserved every command. Original demo 4 became replay demo 3. Match
by command bytes, not renumbered IDs.

Checked both target and measured end-effector matrices on all five
original G1 episodes and all six accepted G1/SO-101 replays. Position
columns matched exactly and rotation errors were below 1e-6. Original
G1 wrist observations use WXYZ, commands use XYZW; both use XYZW on
fresh Lab 3.0 replay. The original matrix representation is unchanged.

NexuLibrary `0edf9a5` compares the calibrated generation run to cheap
brightness augmentation and the qualified scripted lift cohorts. Eight
distinct 359-tick stack trajectories from two parents, 1/4 success per
split. Checked all 2,872 raw ticks and both readers on 1,795 eligible
two-command windows. The lift cohort, not these fixed-length derivatives,
provides timing and grasp variation. No reserved scoring seeds entered
either training set. `f204236` also fixes brightness suite selection for
visual PPO by checking video modality. Curriculum: 32 passed, 8 skipped.

### Shared AutoData qualification

NexuLibrary `ac548ed`, `tests/robotics/benchmarks/run_autodata.sh`;
see `reports/robotics/unitree_g1/autodata.md` and the SO-101 report
above. Tested installed lock `2d6921c2…`, one CPU PhysX environment
and RTX cameras. The maintained APIs, not the broken stock CLI, ran
all three paths. No conversion of joint policies to Cartesian commands.

| Mode | Train / test native successes | Matched LeRobot/Lance windows |
|---|---|---:|
| SO-101 20 Hz stack | 1/4, 1/4 | 1,795 |
| G1 50 Hz original `idle_right` | 4/4, 1/4 | 2,160 |
| G1 50 Hz automatic `object_lifted` | 2/4, 2/4 | 1,642 |

Verified original and annotated file hashes, action bytes, disjoint
parent groups, all attempts, measured joint paths, calibrated images,
current/next command windows and terminal padding. The G1 variants
shared both parent digests and all eight initial object positions by
attempt. Count neither as additional independent starts. Deliberately
duplicating a parent, action digest or generation seed or changing the
annotated digest failed before export. HDF5 and LeRobot regression:
81 passed. This qualifies native generation and annotation, not human
teleoperation, Newton MimicGen or Apple-to-Plate controller transfer.
