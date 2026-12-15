# NexuML CUDA images

The three Linux amd64 profiles use the same NexuML and NexuML Library source.
Choose the profile by the workload and the host driver.

| Profile | Runtime | Workload |
|---|---|---|
| `cuda12.8.1` | Python 3.13, CUDA 12.8 | Existing training environment |
| `cuda13.0-all` | Kit Python 3.12, CUDA 13.0, Isaac Sim and Isaac Lab | Training with Isaac, MuJoCo, and LeRobot |
| `cuda13.2.1` | Python 3.13, CUDA 13.2 | Current training environment without robotics packages |

Build from the repository root:

```sh
docker build --platform linux/amd64 -t nexuml:cuda12.8.1 .
docker build --platform linux/amd64 -f containers/isaac/Dockerfile -t nexuml:cuda13.0-all .
docker build --platform linux/amd64 --build-arg CUDA_VERSION=13.2.1 \
  --build-arg BASE_CONTAINER=nvidia/cuda:13.2.1-base-ubuntu24.04 \
  -t nexuml:cuda13.2.1 .
```

The two training profiles share `Dockerfile` and the `classic` and `rl-worker`
dependency profiles. Resolution selects compatible wheels for the declared CUDA
family at build time. The regular image publisher builds these two profiles.
The [robotics image](isaac/README.md) keeps the vendor Kit base and resolves
its own compatible overlay. Images record the resolved package inventory in
`/env/nexuml-packages.json`. GPU validation is separate.

Use the immutable digest when extending an image with a worker adapter.
Experiment data, private scenario libraries, and credentials are runtime inputs.
