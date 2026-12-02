# Public robotics workflow evidence

## Scoped Ray Jobs upload and Ray Train (3.2)

On 2026-12-01, SDK job `raysubmit_ztHevsdefhyKZ6Ba` trained Gymnasium
`CartPole-v1` through the ordinary NexuML worker CLI. The task-owned harness
started two CPU Ray 2.57.0 worker nodes on one host. Each learner reserved one
CPU. The driver reserved no GPU and built a job-local Python 3.12 environment
using the checked-in uv lock with `library`, `ray`, and `reinforcement`.

The trusted scenario used `submit_ray_job(spec, scenario_file=source,
stage_files=("check_layer.py",))` with the shared execution profile. Both Ray
node IDs recorded the expected bias from the selected sibling safetensors,
imported the staged `check_layer.py`, and used the job's Python prefix. The
unselected sibling was absent. The driver finished with 32 global frames, two
batches and eight optimizer steps. Rank zero wrote a trainer checkpoint and
exported the complete policy. The job succeeded; temporary local artifacts and
the test cluster were cleaned up.

This proves logical multi-node placement and scoped inputs, not separate-host
GPU execution or private SO-101 viewing.

## Installed CLI lifecycle and user component (3.3–3.4)

Fresh NexuML and library wheels, installed outside the checkouts, ran the normal
commands on a task-owned CPU Ray cluster with a prepared job environment. No
`tests/` checkout was present.

| Command | Ray submission | Result |
|---|---|---|
| `train --config …` | `raysubmit_ixJ2bw8dWzWaL5V6` | 32 frames, eight optimizer steps |
| `train --config … --trainer-checkpoint …` | `raysubmit_zgRujE7n9UnJ5Y3N` | 64 frames, 16 optimizer steps |
| `export --config … --checkpoint … --output …` | `raysubmit_DibmeDcA6TC7R7LF` | Complete policy package |
| `evaluate … --config … --device cpu` | `raysubmit_3AsDkGZmTAAkNjdb` | Evaluation completed |
| `play … --config … --viewer headless --steps 8` | `raysubmit_6HbTs2ZcS12BEvBG` | Eight transitions |
| `play` with a missing package | `raysubmit_EzkmZyL8tfvPJTrq` | Worker diagnostic and failed job status |

`nexuml train tutorial-cartpole-encoder` completed 32 frames locally and with
`--execution-profile` on Ray (`raysubmit_qLk2e3eSbAVWGxyG`). The tutorial library
was installed as a wheel. In fresh processes without the tutorial checkout, each
checkpoint and its exported package produced the same eight encoder features,
action logits, and deterministic action for `[0.03, -0.02, 0.01, -0.04]`.
The Ray export ran in `raysubmit_NAV7h8K4sz49KVpR`. Temporary artifacts were
removed after verification.

## Live training matrix (4.1–4.3, 6.2)

Each cell ran `python -m nexuml.cli.main train --config scenario.yaml`, adding
`--watch <port>` for live cells. Each config selected the recipe in its row,
one update epoch, minibatches of half the rollout batch, and no fit evaluation.
Headless used a batch of 16 frames; live used 64. Isaac used two native
environments and the RTX 4080 SUPER (driver 610.43.03, Torch 2.11.0+cu130,
Isaac Lab 3.0.0, Sim 6.2.0). Gymnasium 1.3.0 and MuJoCo 3.12.0 used CPU learners
and native RGB; MuJoCo rendering used EGL. The Ray cells used ordinary
`ray-jobs-sdk` on a task-owned Ray 2.57.0 cluster on the same host, with the
prepared workstation Python. No site or private library was required.

| Recipe | Target | Watch | Transitions | Optimizer steps | Exit | Checkpoint file |
|---|---|---:|---:|---:|---|---|
| `cartpole-ppo` | Local | — | 32 | 8 | 0 | `epoch=0-step=8.ckpt` |
| `cartpole-ppo` | Local | 33251 | 65,536 | 4,096 | 0 | `epoch=0-step=4096.ckpt` |
| `cartpole-ppo` | `raysubmit_sz9txwitGMSU31sZ` | — | 32 | 8 | Succeeded | `epoch=0-step=8.ckpt` |
| `cartpole-ppo` | `raysubmit_WrXvM5Fs48ukJE8P` | 33327 | 65,536 | 4,096 | Succeeded | `epoch=0-step=4096.ckpt` |
| `mujoco-cartpole-ppo` | Local | — | 32 | 8 | 0 | `epoch=0-step=8.ckpt` |
| `mujoco-cartpole-ppo` | Local | 41183 | 65,536 | 4,096 | 0 | `epoch=0-step=4096.ckpt` |
| `mujoco-cartpole-ppo` | `raysubmit_KUDE4Tm7LxATDWxp` | — | 32 | 8 | Succeeded | `epoch=0-step=8.ckpt` |
| `mujoco-cartpole-ppo` | `raysubmit_ibv7embNnCjueeSj` | 51719 | 65,536 | 4,096 | Succeeded | `epoch=0-step=4096.ckpt` |
| `isaac-cartpole-ppo` | Local | — | 32 | 8 | 0 | `epoch=0-step=8.ckpt` |
| `isaac-cartpole-ppo` | Local | 40175 | 8,192 | 512 | 0 | `epoch=0-step=512.ckpt` |
| `isaac-cartpole-ppo` | `raysubmit_VaNAdKE5ghYBrE35` | — | 32 | 8 | Succeeded | `epoch=0-step=8.ckpt` |
| `isaac-cartpole-ppo` | `raysubmit_e8Csk2CK74nKqcxn` | 58579 | 8,192 | 512 | Succeeded | `epoch=0-step=512.ckpt` |

Artifacts were under each owned run's
`logs/.experiments/tensorboard/NexuML/<recipe>_v0/checkpoints/`; disposable
matrix artifacts were removed after the checks. The browser connected to the
listener announced by the training worker, showed changing canvas frames,
disconnected and reconnected before the run ended. No live run left a listener
after exit, and headless runs opened no spectator. The Gymnasium and MuJoCo
provider tests also compared native seeded transitions with and without RGB
spectating. The Isaac native tests checked isolated spectator storage,
unchanged sensor trajectories, and cleanup after port collision and startup
failure. These are functional results, not policy-quality measurements.

## Clean dependency checks (5)

The workspace-generated lock installed the public MuJoCo profile with
`uv sync --locked --python 3.12 --extra library --extra ray --extra mujoco
--extra spectator` into an empty environment. `mujoco-cartpole-ppo` completed
32 transitions and eight optimizer steps. Isaac, Kit, LeRobot, and NexuLibrary
were not installed in that environment. The existing cu128 container lock was
regenerated with the existing uv resolver.

`python scripts/refresh_robotics_profile.py --output /tmp/opencode/nexuml-nex212-cuda-candidate`
found and tried cu134, cu132, then cu130. Isaac Lab 3.0.0 requires Torch 2.11.0,
which the cu134 and cu132 indexes did not supply. The cu130 project lock resolved,
but uv binary-only admission rejected `antlr4-python3-runtime==4.9.3`. Therefore
there was no clean candidate to run on the RTX and no candidate was published.
The prepared cu130 environment in the public matrix is not a clean binary/image
qualification. Both private image consumers still point at the working digest.

The subsequent clean **vendor-base overlay** resolves a different install target
from the pip simulator. Lab 3.0.0 requires Hydra unconditionally. Locked Hydra
1.3.7 and OmegaConf 2.3.1 both request ANTLR 4.9.x; PyPI lists only sdists for
4.9, 4.9.1, 4.9.2 and 4.9.3. The upstream Hydra 1.4.0rc3 wheel instead requires
OmegaConf `>=2.4.1rc1,<2.5.0.dev0` with no ANTLR dependency. In a clean Python
3.12 environment, those wheels (OmegaConf 2.4.1rc3) parsed a Hydra override and
resolved a dependent OmegaConf interpolation with no `antlr4` module installed.

With that change, a wheel-only pip simulator install still rejects `idna-ssl`
from `isaacsim-kernel`. The pinned full NVIDIA distribution already contains
`idna-ssl==1.1.0` in Kit’s pip archive. Selecting `isaaclab[ov,viser]` on that
base avoids installing a second simulator. The workspace `isaac-image` group
passed `uv sync --locked --python 3.12 --group isaac-image --no-build
--no-install-workspace --dry-run` in an empty prefix (316 third-party packages);
its hashed export excludes pip Isaac Sim and LeRobot. With this profile cu134
and cu132 still lack the required Torch 2.11.0, and cu130 resolves.

The clean Docker build from that group and NVIDIA's pinned base succeeded.
In the image, Lab 3.0.0, Hydra 1.4.0rc3, OmegaConf 2.4.1rc3, Torch 2.11.0+cu130,
Ray 2.57.0 and Viser 1.1.1 imported or reported their expected versions; the
Hydra override/interpolation check passed. Kit imports from `/isaac-sim`, the
vendor ROS 2 bridge is present, and neither ANTLR nor LeRobot is installed.
Kit's bundled legacy `idna_ssl` shim itself cannot be imported on Python 3.12
(`ssl.match_hostname` was removed); ordinary `aiohttp` imports successfully
without it. The overlay does not replace or call the shim.

The exact-image refresh on the RTX 4080 SUPER rejected cu134 and cu132
(no Torch 2.11.0) and selected cu130. The candidate's `pyproject.toml` and
`uv.lock` matched this checkout. Local Docker image
`sha256:e7be014c21cd6af84190962ba7a03391a1d9704fc7c60654aafaab91115f5706`
reported Torch 2.11.0+cu130, CUDA 13.0, Lab 3.0.0 and Kit
`6.2.0-rc.14+release.52805.02189a84.gl`. Its installed CLI completed 32
physical Isaac CartPole frames with eight optimizer steps. Chromium also decoded
the editor from that same image over loopback WebRTC: live 1920×1080 video,
consecutive presented frames 1169→1170, advancing RTP timestamps, and 18
distinct quantized red levels. This is runtime evidence, not a registry digest.

The private refresh workflow adapts the protected-default-branch refresh,
source bounds and commit verification from `feature/container-build-profiles`
(`d5495635`). The Python inputs are the workspace declarations and generated
lock. The general-purpose container branch's Python/toolkit matrices and
parallel lockfiles are not inputs to this Kit overlay.

Harbor manifest `sha256:945c93876354a4174520e0a68bc658ce13a05e41891420c5223b3d36e9f2be6e`
was read back from `library/nexuml-isaac`; its bytes hashed to this digest and
its config digest matched the tested Docker image ID above. Running the Job's
exact training command locally returned 32 frames and 8 optimizer steps. The
packaged Chromium decoder also passed against that image, using the editor
container's network namespace and no published port (1920×1080, frames 4→5).
The CIP verification Job `isaac-verify-pc8cg` stayed Pending until its
40-minute Job deadline (2026-12-01 23:12 UTC). The scheduler reported
insufficient GPU capacity on the eligible node. Kubernetes removed the
unscheduled pod and the verifier deleted the Job. Neither container path
ran on CIP; both deployment digests were retained.

On 2026-12-02, Job `isaac-verify-c54h7` completed on `cip-gpu-3`. Kubernetes
pulled the Harbor manifest above for training and reused it for the editor.
On the RTX 4000 Ada Generation, Torch 2.11.0+cu130, CUDA 13.0 and Lab 3.0.0
completed 32 physical CartPole frames and eight optimizer steps. Chromium
decoded the editor over pod loopback: 1920×1080, presented frames 4→6, media
time 0.079381→0.103457 s and 17 quantized red levels. Kit logged
`NVST_R_BUSY` during startup before the successful decode. This checks editor
availability, not sustained streaming or external client routing.

Kubernetes stopped the editor on completion; the Job and its pod were
confirmed absent afterward. `.k8s/isaac/pod.yaml` and `.k8s/isaac/job.yaml`
now pin that verified manifest. Neither template was applied to the live cluster.

## Fresh policy and checkpoint continuation (6.3)

For each public recipe, a 32-frame training run was exported through
`nexuml export <recipe> --checkpoint <ckpt> --output <policy>`. Fresh native
processes ran `nexuml evaluate <policy>` for two bounded episodes and
`nexuml play <policy> --steps 16 --seed 7`. With the same task and seed, the
checkpoint-built and exported policies produced identical actions, rewards,
termination flags and truncation flags in fresh processes. Gymnasium reached
three terminations in 32 steps, MuJoCo reached six in 32, and Isaac reached two
in 320. `nexuml train --config <scenario> --trainer-checkpoint <ckpt>` with a
64-frame target advanced all three from 32 to 64 frames and from eight to
16 optimizer steps. Temporary outputs were cleaned up. No WebRTC or policy
quality claim is needed for these functional checks.

## Clean walkthrough and component authoring (6.1)

In empty Python 3.12 environments, the tutorial's local Gymnasium and MuJoCo
commands each completed 512 frames and 320 optimizer steps. MuJoCo also trained
in a separately synced job-owned environment on a local Ray Jobs cluster
(`raysubmit_iqe7eRf3YsVjFZhg`): 32,768 frames, checkpoint written, Viser connected
from the browser, and the listener closed after exit. No private checkout,
worker image or site profile supplied dependencies.

The tutorial library was installed without pulling its unrelated example
extras. The documented tensor probe printed CartPole width 8 and Pendulum
width 16. Editing only the CartPole scenario width and reinstalling the same
library changed the results to 12 and 16. No component, task, framework, or
package registration changed. This walkthrough used a prepared Isaac runtime;
the separate binary-only vendor-base image passed the RTX check above.
