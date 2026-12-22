# Design

## Context

The public reader lives in `library/src/nexuml_library/data/lerobot.py`. The exporter in the same directory writes joint names where available. NexuML exports can supply additional metadata through `src/nexuml/data/exported.py`. Third-party recordings may have no NexuML configuration. The SO-101 camera and joint-reach layouts differ.

## Goals / Non-Goals

**Goals** — Give the operator one local command and a portable recording for comparing successful demonstrations and failed rollouts today.

**Non-goals** — Live policy execution, a viewer framework, cloud downloads, a custom server, simulator reconstruction and guessed cube poses.

## Decisions

1. **Start with upstream tools.** Test the [native importer](https://rerun.com/docs/convert/lerobot) and the [LeRobot visualizer](https://github.com/huggingface/lerobot/blob/main/src/lerobot/scripts/lerobot_dataset_viz.py) against both installed readers. Use a public extension if it preserves selection, named channels, extra signals and a single recording. Otherwise share the existing local frame-opening functions and one small logging loop in `library/src/nexuml_library/visualization/rerun.py`. Read unnormalized individual frames without windowing, training splits or augmentation. Avoid subprocesses, monkey patches, internal RRD columns, intermediate exports and full-dataset decoding.
2. **Keep the CLI thin.** Add `nexuml visualize ROOT --episode ID [--output FILE.rrd]` in `src/nexuml/cli/main.py`. Resolve a trusted installed robot through existing component lookup or explicit local geometry for external data. Expose a robot override only where needed. Keep SDK imports lazy in an optional library extra. No private catalog dependency for plain datasets.
3. **Map measured positions explicitly.** Use existing physical contracts and recorded names before extending export metadata. NexuLibrary owns geometry, mesh resources, asset conventions and calibration in its SO-101 robot definition. Validate at home, asymmetric poses and jaw endpoints against the Isaac reference. Use [UrdfTree and joint transforms](https://rerun.com/docs/convert/urdf) once per model and sample respectively. Map six measured camera positions in radians. For reach use named position channels only, with the fixed jaw from the matching definition. Never infer units from magnitude or execute dataset-supplied code.
4. **Make errors visible.** Provide one blueprint for 3D, available views including front/workspace and wrist, measured and processed targets in compatible units, separate raw actions, optional teacher/proposal, instruction and outcomes. Preserve frame indices and recorded time with explicit time units. Label missing streams and avoid interpolating state through gaps. Use direct SDK save or viewer output. Stock `rerun --serve-web` owns remote serving.

## Risks / Trade-offs

- A plausible but incorrect pose → reject ambiguous mappings and compare transformed landmarks numerically against a trusted reference.
- Decoding can dominate export → stream only the requested episode and measure time, peak memory and file size on a representative run.
- Package changes → test the workspace lock and optional install without runtime version gates.

## Migration Plan

Ship additively. Older exports remain inspectable without geometry. Removing the optional extra leaves all other commands intact.
