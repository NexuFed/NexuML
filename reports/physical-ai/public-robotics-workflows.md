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
GPU execution or private SO-101 viewing. The twelve-run matrix is not complete.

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
