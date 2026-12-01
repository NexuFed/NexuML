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
