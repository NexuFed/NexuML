# Design

## Context

The public `cartpole_ppo()` in `library/src/nexuml_library/scenarios/reinforcement/gymnasium.py` returns the experiment it describes. The Isaac learning recipe starts with a different scenario and then replaces its environment, network and PPO settings. A private consumer imports a helper from that example namespace. The generic learner, compiler, collectors and inference package are already separate; replacing them would not fix this authoring problem.

The current checkout has local Isaac Viser training evidence, a one-worker headless SDK Jobs run, and separate private distributed and WebRTC observations. It has no complete three-backend matrix. A MuJoCo Warp probe is not training evidence for `InvertedPendulum-v5`. The image-profile refresh implementation is on `feature/container-build-profiles`, not in this checkout.

## Goals / Non-Goals

**Goals:** make an experiment readable from its definition and make writing a reusable library component an ordinary user task. Make native semantics explicit where the provider cannot discover them; make placement and spectating independent of the experiment. Installed public packages must be enough for public tasks. Private downstream code is a consumer, never a public test dependency.

**Non-goals:** a common CartPole state/action encoding, a universal task class, another configuration language, a new learner, a new graphics engine, a performance target, provisioning a cluster/VPN, or making WebRTC a public playback requirement. Do not remove private editor streaming. This design does not qualify ROS hardware, every advanced task, or alternative physics engines.

## Decisions

### 1. Four owners; one resolved experiment

| Owner | What an author puts there | What does not belong there |
|---|---|---|
| Native task (`task.py` for a custom task) | Registration, assets, reset, reward, termination, outcome, native observation order and actuator mapping | PPO, hostnames, viewer ports |
| Environment definition | Native task selection, portable observation/action fields, bindings and physical semantics that cannot be inferred | A table of known tasks or hand-copied source digests |
| Scenario (`scenario.py` or a shipped registered factory) | Environment, actor, action interpretation, algorithm, collector geometry, budget and evaluation intent | Site launch code, workstation dependencies or display camera calculations |
| Launch settings | Destination, learner placement/resources, job runtime profile, optional spectator and connection details | A replacement reward, actor, simulator or checkpoint meaning |

Keep trusted `scenario()` → `ScenarioSpec` → resolved config. A stock task uses its upstream implementation; a custom task supplies an importable native module. Stock Gymnasium remains the discrete example; use the existing gym provider for continuous MuJoCo, not a second adapter keyed to `InvertedPendulum-v5`. The stock Isaac recipe selects the maintained native task and intended physics explicitly. Keep useful tuned defaults visible. Extract only the PPO construction that is genuinely shared into `nexuml_library.reinforcement`; pass the actual actor/action interpretation rather than cloning a continuous scenario to produce a categorical one. Keep actor architecture editable without having to duplicate native bindings.

Move example-specific Isaac registration, CartPole/Franka action maps, grouped task classifications, segmentation labels and camera poses to their task definitions. Keep reusable binding, device, unit, action-bound, terminal-frame and teardown checks in the provider. Use the existing native configuration hook; no new registration service. Apply the same rule to the existing CARLA lane task and simulated ROS 2 joint-reach: retain clock/frame matching and actor cleanup, fresh-state and command checks in the transports; keep the fake transport in tests. No new integrations are needed for either.

#### Writing components in a user library

A user adding behavior to an existing library should normally touch one component module and the scenarios that use it. If an importable PyTorch module is a single-tensor transform, use `nn_module(...)` directly. If it needs NexuML information such as inferred input width, use the existing typed `LayerDefinition`, `@layer(...)` and `build(context)`; colocate the runtime in the same file. Declare intrinsic settings once (e.g. `width`); let `LayerSpec` own key wiring. Other component roles keep their corresponding public types; there is no robotics-specific plugin API.

Use NexuMLTutorial's existing `nexuml.libraries` package entry point for the worked example. Write one small observation encoder, then import it from two scenarios and give it different widths. The second use changes the scenario, not the implementation. Show the code a person writes separately from one-time library installation. Exercise the installed library on a Ray worker and load the exported policy in a fresh process to catch reliance on the tutorial checkout or the submitter's imports.

Use private SO-101 as the downstream check for the same workflow. Select a shared project dependency profile; task, scenario and component files should contain no capture bookkeeping, copied digest lists, example lockfile or launcher. Keep genuine weight verification with the artifact loader and dataset provenance with the capture/reader tools. Test those checks independently; a task author need not reproduce a dataset to change a reward or use a new encoder.

### 2. Resolve a contract once; check two kinds of compatibility

In `src/nexuml/training/reinforcement.py` the learner calls `describe()` and then `compile(scenario)`, which calls it again. Pass the resolved `InteractionContract` through compilation into `CompiledPolicy` and PPO construction. Do not globally cache a simulator or probe on the Ray submitter. At worker construction compare native spaces, bindings and resolved action geometry against the declaration, rather than calling `describe()` again and comparing a declaration to itself. For types that cannot introspect physical meaning, use the task's typed mapping and a known-action native test.

- **Act/evaluate/play:** compare field names and order where relevant, shapes, dtype, bounds/cardinality, units, timing, action mapping and preprocessing/history ownership. Preserve group semantics and final-observation behavior. Ignore display settings and descriptive prose. Complete policy export still includes the actor, processing and action adapter; verify fresh-process inference.
- For native mappings that cannot fit the affine physical fields, such as Handover's joint and tendon limits, use a versioned task-owned mapping ID on the action field. The task's native verification must check the actual mechanism before use. An ID is not a substitute for that check; a policy lacking a required ID cannot use the mapping.
- **Resume:** reuse the learner's continuation checks on local and remote paths. Include task-defining configuration/identity, algorithm/optimizer state and required rollout/world geometry; preserve the existing treatment of a remaining frame budget. Record task revisions where changed native code is not described by config. Replace raw `interaction` equality in `execution/ray_job.py` rather than weakening checks to tensor shape alone. Fail explicitly on an old artifact if its required semantics cannot be established.

Use `scenario.policy_evaluation` for how to score a policy; leave cadence/at-start with the training schedule. Retain independent evaluation placement, timeout and video constraints, rather than treating a scheduled snapshot as in-process Isaac evaluation. Use the existing transition outcome fields for task success, named errors and violations. Validate shape, dtype, device, finiteness and consistency; reduce according to the declared outcome (e.g. final error versus summed violations). Capture the ending state before reset. Core need not recognize `joint_error_rad`, and removing a reward term need not remove success. No general metric expression language.

### 3. Carry the scenario to the worker; do not turn submission into training

Keep local execution direct. For `ray-jobs-sdk`, strip the **outer** transport and credentials once, not the selected **inner** execution. Put a typed inner selection on the SDK launch profile reusing existing local or Ray Train/cluster settings; reject an inner submission backend. Single-process jobs can retain their direct default. For distributed jobs reserve the learners' GPUs on their ranks, not again on the outer driver. All processes use the selected job-local Python environment, including on separate worker nodes.

Use the SDK working-directory facility with a small staged directory, not `working_dir: "."` against the user's checkout. For installed recipes use the public package. For trusted-file scenarios, use the selected scenario directory as the boundary, carry the entrypoint and declared relative sibling inputs, and preserve their import root on every rank. Reuse explicitly selected project installation inputs for locked setup. Do not discover imports by running a simulator, ship arbitrary parent directories, or treat a remote checkpoint as a local asset. Reject escaping paths/symlinks and never copy credentials. The site profile supplies address, CA, selectors, storage and routable worker information. No second installer or scenario-specific submission wrapper.

`configs/execution/ika-isaac.sh` currently carries sibling code, initial weights and distributed execution; `configs/execution/ray.yaml` alone does not. Replace the private caller only after the actual workload sees its weights on both ranks and the designated sampling rank serves the viewer. Keep private assets/results private. Remove production dispatch to `tests/fixtures/physical_ai_acceptance.py`; the test harness must invoke installed product commands. Keep package/dataset integrity, cancellation handling and cleanup at their owning boundaries.

### 4. Attach Viser to an existing training runtime

Propagate launch settings to the collecting runtime's build context. Default to headless. For Isaac reuse the private read-only native Viser path; move camera setup to the owning worker. Prefer supported viewer APIs to pinned upstream source checks. Where an installed version cannot guarantee read-only behavior, isolate the narrow version-specific guard or reject that mode; never remove a guard and expose mutation.

For classic Gym and Gym-backed MuJoCo, publish native `rgb_array` frames from **one** selected live environment to Viser. Reuse the optional RGB rendering boundary in `interaction/runtime.py` and the provider's `render_frame()`; adapt its evaluation-only, single-environment restriction for a selected training vector slot without changing recording semantics. Render at a bounded spectator rate and drop stale display frames rather than blocking collection on a browser. Do not construct a second environment or select the `image_shape` policy-input variant to get a view. For remote runs report the owning worker/pod and loopback port so the user can forward TCP there, not to the submission driver. Keep endpoint ownership unambiguous across concurrent jobs; release it with the runtime.

### 5. Separate dependency resolution from runtime proof

Reuse `containers/profiles.toml`, `scripts/container_refresh*.py` and `.github/workflows/container-refresh.yml` from the profile branch where applicable rather than introducing a robotics-specific resolver. The root and library `pyproject.toml` files own Python dependency intent; uv generates the workspace lock. Container platform constraints and generated binary exports are build inputs derived from the selected profile, not another hand-edited Python graph. Keep cu128, a current cu13 line, selectable MuJoCo without Kit, and LeRobot separate from Isaac. Ordinary Ray workers remain stock.

Enumerate official cu13 wheel families newest first and check Python, Torch, driver, native simulator and graphics compatibility for the requested profile. Keep the newest candidate that resolves **and passes on the target RTX**; neither this branch's cu130 nor the other branch's cu132 is a promised winner. Prefer official package/vendor indexes. An ordinary project installation can use official upstream Git if required, with uv recording the resolved revision; it does not bypass the binary-only dependency rule for the robotics image. Report an upstream binary blocker rather than staging or rebuilding dependencies. Keep necessary container-only exceptions out of public package metadata.

Replace the manually staged upstream checkout/cache, wheel files and independent requirements lists in `containers/isaac/Dockerfile` with the profile installation. Keep a readable application Dockerfile and supported native graphics/Kit base when needed. Build the private full Isaac editor and headless runtime as one image, verify the **same artifact** for headless Lab execution and private editor/WebRTC authoring, then promote by digest through existing trusted automation. `.k8s/isaac/pod.yaml` and `job.yaml` should consume that digest. Keep the private registry and UDP-capable editor route distinct from public image tags and TCP-only training spectators. No runner image or live network changes.

## Risks / Trade-offs

- **Real backend differences →** test each native task; common commands do not make a discrete policy usable with continuous force.
- **A smaller example could hide a correctness check →** keep focused native known-action, reset/terminal, frame identity, artifact integrity and read-only viewer tests outside recipes. A scalar-field mock cannot prove physics or a live viewer.
- **Image refresh or cluster capacity may block one path →** name the failing candidate, dependency or placement; retain last verified images and continue independent local/Ray work. Don't replace a blocked cell with a different backend, worker count or playback.
- **Published recipes and old checkpoints can lose names →** migrate real callers and document replacements; keep old artifacts intact. Report unsupported old semantics rather than silently upgrading weights or promising backward compatibility.

## Migration Plan

1. Start with stock Isaac CartPole and one external custom task. Use a public lightweight fixture for CI and the existing downstream two-worker task privately. Validate the author boundary, policy compatibility and outcomes before sweeping the other examples.
2. Move recipe callers, discovery entries, packaging, tests and docs together. Fold the wrapping `configs/robotics/isaac_cartpole.py` into the canonical recipe/launch example. Move the custom centering package beside its custom-task example or fixture before removing the extra wheel package. Keep `so101_public_bc.py` with offline LeRobot examples. Move Humanoid internally only after it runs there; keep generic public coverage using InvertedPendulum. Do not move other private IP into public fixtures or conflate moving a recipe with revoking earlier public releases.
3. Coordinate active specs at implementation time: `add-mujoco-reference-workflows` currently names public Humanoid; revise its ownership without dropping independent Reacher/Meta-World work. `qualify-physical-ai-workflows-via-ray-jobs` has site-specific, remote-only acceptance; retain that campaign's constraints without applying them to these local tutorials. `decouple-simulation-learning-and-evaluation` and `generalize-isaac-native-configuration-and-marl` own private WebRTC and native spectator checks: retain them, do not require WebRTC for these public runs. Reconcile packaging assumptions in `add-isaac-physical-ai-backend` and the separate `container-build-profiles` branch before integrating their deltas. Preserve historical evidence as scoped, not evidence for a new mode.
4. Prove ordinary installed submission and the downstream workload before removing the script. Publish the tutorial against a public version that actually supplies the recipes. Until replacements pass, retain prior working launch inputs/image digests; rollback by reverting the affected change or restoring the previous consumer digest, not by weakening validation.
