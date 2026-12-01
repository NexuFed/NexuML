# Isaac workstation on Kubernetes

Use the [combined Isaac image](../../containers/isaac/README.md) from a
**network-restricted Harbor registry**, pinned by manifest digest. `pod.yaml` starts the
editor and bundled ROS 2 bridge; `job.yaml` runs separate headless training
using the same image. Use Kubernetes and Harbor only. No node login, image
preload, host networking, public Service, or node firewall change is needed.

## Registry and storage

- In this cluster, use the internal Harbor `library/nexuml-isaac` repository.
  The `library` project permits anonymous pulls **within the restricted
  network**; do not mirror it to a public registry. Both manifests reference the
  existing `rglitza/regcred` Harbor pull Secret. Do not commit credentials.
- Both workloads use one NVIDIA GPU and the `nvidia` RuntimeClass. The template
  targets compatible AMD64 RTX nodes; it may remain Pending until one is free.
- Both mount the `seaweedfs` claim. The Isaac process runs as `1234:1234` and
  needs write access to `/mnt/persistent/nexuml/isaac-workstation`. Do not
  recursively change ownership on an existing shared volume.

## Qualify a replacement

The **Refresh private Isaac image** workflow builds on the CPU runner and sends
the candidate digest to a short-lived Job on a compatible `cip-gpu` node. It
runs CartPole first, then starts the editor on the same GPU. Chromium decodes
the stream inside that pod. The check needs no Service, NetBird enrollment,
node access or persistent volume. Deleting the Job also deletes its editor.

Configure the `isaac-harbor` Actions environment for the protected default
branch only: `HARBOR_USERNAME` and `HARBOR_TOKEN` for the two internal image
repositories, and `ISAAC_KUBECONFIG` for namespaced Job creation, observation,
logs, deletion and reading the workstation network policy. Use the existing
site CA. Harbor's `library` project allows anonymous reads from the site
network; this workflow publishes no image to GHCR or Docker Hub.

The workflow tries the official CUDA families newest first. A changed
`pyproject.toml`/`uv.lock` pair is returned for review. Scheduled and manual
runs stage and verify candidates. Only a protected default-branch push tags
an image `verified-<commit>` after the checked-in pair passes on the GPU.
Update `pod.yaml` and `job.yaml` together using the reported **manifest digest**.
Neither publishing a candidate nor failing a check modifies a running workload.

To recheck two existing private digests from a site checkout:

```bash
bash .k8s/isaac/verify-job.sh "$ISAAC_IMAGE_REF" "$DECODER_IMAGE_REF"
```

On a busy cluster, pass an optional third argument: extra seconds to allow
for scheduling (default 600). The pod still gets at most 40 minutes on the
node. If the Job deadline expires, refresh stops without selecting an older
CUDA family.

## Enroll a pod-local NetBird peer

The installed operator supports `netbird.io/setup-key` and `NBSetupKey`.
Use its **sidecar** path, not an HTTP ingress or a route to a public node.
The operator gives the sidecar `NET_ADMIN` for the Pod network namespace;
the Isaac process stays non-root with all capabilities dropped.

1. [Install NetBird on the laptop](https://docs.netbird.io/get-started/install)
   and sign in to the same NetBird account that will enroll the Pod.
2. In [Access Control](https://docs.netbird.io/manage/access-control), create
   a group dedicated to the Isaac peer and allow only the trusted laptop
   group → Isaac peer group on **TCP 49100** and **UDP 47998**. Check broader
   policies (especially `All → All`) before exposing Isaac. The stream has
   no built-in authentication. Use a scoped, short-lived setup key that
   auto-assigns the Isaac group. Do not share the key in chat or commit it.
3. Provision the Secret `isaac-netbird-enrollment` with key `setup-key` in
   `rglitza` through the normal secret management path. Apply `netbird.yaml`:
   it references the Secret and denies direct cluster ingress to the editor.
   NetBird may fall back to a relay. Check actual UDP media before relying on
   this policy in production.

```bash
kubectl apply -f .k8s/isaac/netbird.yaml
kubectl -n rglitza wait nbsetupkey/isaac-workstation \
  --for=condition=Ready --timeout=30s
```

## Start and connect

`pod.yaml` is pinned to the verified Harbor digest. If updating the image later,
change both workload manifests to the new verified digest. Check admission:

```bash
kubectl apply --dry-run=server -f .k8s/isaac/pod.yaml \
  -o jsonpath='{.spec.containers[*].name}{"\n"}'
```

Confirm the output contains **`isaac netbird`** before applying. The webhook
can fail open; an accepted manifest without the sidecar is not a working
setup. The Isaac launcher waits at most 90 seconds for a pod-local address
on `wt0` and advertises that address for WebRTC. It does not use a node IP
or a ClusterIP.

```bash
kubectl apply -f .k8s/isaac/pod.yaml
kubectl -n rglitza logs -f isaac-workstation -c isaac
```

After `Isaac Sim Full Streaming App is loaded.`, get the Pod's VPN address:

```bash
kubectl -n rglitza exec isaac-workstation -c netbird -- netbird status --ipv4
```

Enter that IP in the [NVIDIA WebRTC Streaming Client](https://docs.isaacsim.omniverse.nvidia.com/6.2.0/installation/download.html).
Confirm video and keyboard/mouse input. A TCP connection alone does not prove
UDP media works; `kubectl port-forward` does not forward UDP.

Check the `isaac` container, not just the Pod phase: NetBird can keep the
Pod `Running` after Isaac exits. `restartPolicy: OnFailure` restarts Isaac
inside the same Pod after a nonzero exit (including a segfault), but does
not detect hangs or restart after a clean exit. Reconnect after Kit loads
again. To adopt this policy on an existing Pod, recreate it once. Before
doing so, confirm the enrollment key is still usable; the peer address
can change when the Pod is replaced.

Use Kubernetes attach for remote editing if needed. Save USD scenes under
`/mnt/persistent/nexuml/isaac-workstation/assets`. The editor exits when the
Pod ends; saved files on the PVC remain. Use a new enrollment key if recreating
a Pod that used a single-use key.

## Try standalone policy playback

Use a separate copy of `pod.yaml` with a unique name and its own run directory.
Keep the private ingress-deny label and the `wt0` address check. Verify that
the approved NetBird setup and policy apply to the new pod before starting it.
Use the current NexuML wheels on the prepared graphics runtime; an older
editor image does not contain the playback launcher fix. Do not run the
editor and policy playback at the same time in that pod.

In a trusted playback scenario for the exported policy, configure the
environment with `WebRTCSpec(advertise_address=os.environ["ISAACSIM_HOST"],
private_network=True)`. Keep the task and observation/action contract used
by the export. Replace the editor's final `exec` line with:

```bash
exec nexuml play "$NEXUML_WORKSPACE_ROOT/runs/cartpole/policy" \
  --scenario-file "$NEXUML_WORKSPACE_ROOT/tasks/play.py" \
  --viewer webrtc --device cuda:0 --num-envs 1 --real-time
```

Use paths to your actual export and scenario. The NVIDIA client decoded
moving Cartpole policy video on this private setup. Provide the task's Isaac assets
through an approved asset route or set `ISAACSIM_ASSET_ROOT` to a prepared
local mirror. Allow several minutes for cold Kit initialization. First
require the CLI's TCP signaling receipt, then check decoded policy motion
through the NVIDIA client over the private TCP/UDP route. Stop the
playback pod and verify the stream closes. An editor stream or a
TCP-only check does not pass policy playback.

## Train

Copy `job.yaml` and choose a new Job name. Keep the same Harbor digest as the editor.
Place your trusted `train.py` with `scenario()` under the PVC's `tasks/`
directory. Leave the scenario's execution backend local. The Job saves logs
under `runs/<job-name>` and has no NetBird sidecar or streaming ports.
Use explicit durable checkpoint and export paths. Scenarios referencing
NVIDIA online assets need outbound HTTPS or a prepared local asset root.

This is a deployment template. Verify image pulling, sidecar enrollment and
actual WebRTC before calling it a working workstation.
