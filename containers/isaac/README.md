# Isaac editor and training image

The private workstation adds NexuML and Isaac Lab to NVIDIA’s full Isaac Sim
6.2 editor. Build from the repository root; the build takes its binary Python
dependencies from the workspace `uv.lock`.

```bash
docker buildx build --platform linux/amd64 --load \
  -f containers/isaac/Dockerfile -t nexuml-isaac:workstation .
docker run --rm --network=none nexuml-isaac:workstation nexuml --help
```

## What uv installs

The `isaac-image` group in `pyproject.toml` selects the Lab, Viser and learning
libraries. Kit, its ROS 2 bridge, WebRTC and its bundled `idna-ssl==1.1.0`
come from the pinned NVIDIA base. The public `isaac` extra selects the pip
simulator instead, for hosts without that base. For source-checkout capture,
offline LeRobot fitting and Arena scoring, use the workspace's `physical-ai`
group on the same interpreter.

Lab requires Hydra for native task presets and CLI overrides. Stable Hydra
1.3 and OmegaConf 2.3 use ANTLR to parse overrides and interpolation; both
require `antlr4-python3-runtime==4.9.*`. Every matching PyPI release is
source-only. A normal `uv sync` may build the source, but `--no-build` cannot.
The image group opts into upstream Hydra 1.4 (currently a release candidate);
uv resolves its compatible OmegaConf wheel, without an ANTLR runtime dependency.
This does not require overriding ANTLR to an incompatible newer wheel.

After changing dependency intent, regenerate `uv.lock` with `uv lock --python
3.12`. To check the **image overlay** without installing it:

```bash
UV_PROJECT_ENVIRONMENT="$(mktemp -d)/env" uv sync --locked --python 3.12 \
  --group isaac-image --no-build --no-install-workspace --dry-run
```

Only the two workspace application wheels are built from this checkout. The
`--locked` sync checks distribution hashes. The workspace’s reviewed native
metadata overrides still apply (for example OvPhysX’s `packaging<24` versus
the selected `25.0`); the frozen install is not a clean upstream `pip check`.

On the RTX build host, `python scripts/refresh_robotics_profile.py --output
/path/to/new-candidate` tests the newest advertised CUDA 13 families first.
The output directory's parent must exist. It writes the selected manifests and
local image ID only after headless CartPole trains on the target GPU. It does
not upload an image or change either Kubernetes manifest.

The [private cluster workflow](../../.k8s/isaac/README.md#qualify-a-replacement)
uses the same workspace resolver and a disposable GPU Job when the build
runner has no GPU. Its decoder is a separate verification tool, not a
dependency of the editor, public recipes or Ray workers. The cu128 build
remains independent of this CUDA 13 refresh.

## Use the image

With GPU access and the NVIDIA license accepted, run a training job with the
normal CLI. Mount an owned writable directory for persistent outputs:

```bash
docker run --rm --gpus device=0 --shm-size=2g \
  -e ACCEPT_EULA=Y -e OMNI_KIT_ACCEPT_EULA=YES \
  -e NEXUML_LOGS_ROOT=/runs -v "$PWD/runs:/runs" \
  nexuml-isaac:workstation nexuml train isaac-cartpole-ppo
```

For authoring, run `/isaac-sim/runheadless.sh --enable isaacsim.ros2.bridge`
on the [private editor route](../../.k8s/isaac/README.md). Editor and training
are separate processes on the same image. Both need their task assets available.
The default image command is Bash; `/usr/local/bin/nexuml-isaac` initializes
Kit before running the selected command.

Keep the deployed digest until its replacement has trained on the target RTX
and a client has decoded that image’s private editor stream. The public Ray
training viewer uses Viser and does not depend on this image or on WebRTC.
